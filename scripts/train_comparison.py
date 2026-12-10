"""Building blocks for the predeclared development-fold comparison.

The public orchestration functions never fit, transform or predict on test rows.
"""
import hashlib
import importlib.metadata
import json
import platform
import time
import uuid
import warnings
from contextlib import nullcontext
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier
from stochtree import StochTreeBARTBinaryClassifier

from academic_split import validate_split
from bart_diagnostics import training_monitor
from mlflow_tracking import LocalTracking
from prepare_features import FEATURES, select_features

# Parámetros fijados de antemano y cotejados con configs/training.json.
CONFIGURATIONS = {
    # Referencia trivial: predice siempre la clase 0.
    'baseline_001': {'algorithm': 'dummy', 'params': {'strategy': 'constant', 'constant': 0}},
    # Regresión logística: regularización, optimizador y límite de iteraciones.
    'logistic_001': {'algorithm': 'logistic', 'params': {
        'C': 1.0, 'solver': 'lbfgs', 'max_iter': 1000, 'tol': 0.0001,
        'class_weight': None, 'random_state': 42}},
    # Árbol de decisión: criterio Gini y restricciones de división y hoja.
    'tree_001': {'algorithm': 'tree', 'params': {
        'criterion': 'gini', 'splitter': 'best', 'max_depth': None,
        'min_samples_split': 2, 'min_samples_leaf': 1, 'class_weight': None,
        'random_state': 42}},
    # Bosque aleatorio: 100 árboles, muestreo y variables por división.
    'random_forest_001': {'algorithm': 'random_forest', 'params': {
        'n_estimators': 100, 'criterion': 'gini', 'max_depth': None,
        'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt',
        'bootstrap': True, 'class_weight': None, 'random_state': 42, 'n_jobs': 2}},
    # Vecinos cercanos: cinco vecinos, pesos y distancia Minkowski.
    'knn_001': {'algorithm': 'knn', 'params': {
        'n_neighbors': 5, 'weights': 'uniform', 'algorithm': 'auto', 'leaf_size': 30,
        'p': 2, 'metric': 'minkowski', 'metric_params': None, 'n_jobs': 2}},
    # AdaBoost: 50 estimadores y tasa de aprendizaje fija.
    'adaboost_001': {'algorithm': 'adaboost', 'params': {
        'estimator': None, 'n_estimators': 50, 'learning_rate': 1.0, 'random_state': 42}},
    # Gradient Boosting: pérdida, etapas, tasa y límites de árbol.
    'gradient_boosting_001': {'algorithm': 'gradient_boosting', 'params': {
        'loss': 'log_loss', 'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3,
        'subsample': 1.0, 'min_samples_split': 2, 'min_samples_leaf': 1,
        'max_features': None, 'random_state': 42, 'n_iter_no_change': None}},
    # XGBoost: etapas, profundidad, tasa y regularización declaradas.
    'xgboost_001': {'algorithm': 'xgboost', 'params': {
        'n_estimators': 100, 'max_depth': 3, 'learning_rate': 0.1, 'objective': 'binary:logistic',
        'eval_metric': 'logloss', 'tree_method': 'hist', 'device': 'cpu', 'n_jobs': 2,
        'random_state': 42, 'subsample': 1.0, 'colsample_bytree': 1.0, 'min_child_weight': 1,
        'gamma': 0, 'reg_lambda': 1, 'reg_alpha': 0, 'scale_pos_weight': 1}},
    # BART binario: cadenas, iteraciones y cantidad de árboles posteriores.
    'bart_001': {'algorithm': 'bart', 'params': {
        'num_gfr': 0, 'num_burnin': 250, 'num_mcmc': 250,
        'general_params': {'num_chains': 4, 'num_threads': 2, 'random_seed': 42},
        'mean_forest_params': {'num_trees': 200}}},
}


def build_pipeline(config_id):
    """Return a new, unfitted scaler and estimator for one fold."""
    if config_id not in CONFIGURATIONS:
        raise ValueError(f'Unsupported configuration: {config_id}')
    config = CONFIGURATIONS[config_id]
    # El registro selecciona la clase concreta; el bucle de ajuste es compartido.
    estimators = {'dummy': DummyClassifier, 'logistic': LogisticRegression,
                  'tree': DecisionTreeClassifier, 'random_forest': RandomForestClassifier,
                  'knn': KNeighborsClassifier, 'adaboost': AdaBoostClassifier,
                  'gradient_boosting': GradientBoostingClassifier, 'xgboost': XGBClassifier,
                  'bart': StochTreeBARTBinaryClassifier}
    if config['algorithm'] not in estimators:
        raise ValueError(f"Unsupported algorithm: {config['algorithm']}")
    # Cada llamada crea clasificador y escalador nuevos, no un modelo final.
    classifier = estimators[config['algorithm']](**config['params'])
    return Pipeline([('scaler', StandardScaler()), ('classifier', classifier)])


def predict_knn_blocks(pipeline, x):
    """Predict every validation row in its original order using bounded blocks."""
    # También se usa para BART: conserva el orden y limita el tamaño del bloque.
    return np.concatenate([pipeline.predict(x.iloc[start:start + 256])
                           for start in range(0, len(x), 256)])


def score_predictions(y_true, y_pred):
    """Score class 1; mark precision undefined when there are no alerts."""
    truth, predicted = np.asarray(y_true), np.asarray(y_pred)
    if truth.ndim != 1 or predicted.ndim != 1 or not len(truth) or len(truth) != len(predicted):
        raise ValueError('Expected equally sized, nonempty one-dimensional labels')
    if not np.isin(truth, [0, 1]).all() or not np.isin(predicted, [0, 1]).all():
        raise ValueError('Labels must be binary')
    # Clase positiva 1; precisión indefinida se registra como cero y con bandera.
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, pos_label=1, average='binary', zero_division=0)
    return {'accuracy': float(accuracy_score(truth, predicted)),
            'precision': float(precision), 'recall': float(recall), 'f1': float(f1),
            'precision_undefined': bool(not np.any(predicted == 1)),
            'confusion_matrix': confusion_matrix(truth, predicted, labels=[0, 1]).tolist()}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_inputs(source, index, split_manifest, preparation_manifest, config_path):
    """Read and verify saved input provenance before real-data training."""
    # Comprueba huellas y configuración, y lee la partición guardada; no ajusta.
    paths = {'source': source, 'index': index, 'split_manifest': split_manifest,
             'preparation_manifest': preparation_manifest, 'config': config_path}
    hashes = {name: sha256(path) for name, path in paths.items()}
    split = json.loads(Path(split_manifest).read_text(encoding='utf-8'))
    prep = json.loads(Path(preparation_manifest).read_text(encoding='utf-8'))
    if hashes['source'] != '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89':
        raise ValueError('Unexpected source dataset fingerprint')
    if (split['source_sha256'] != hashes['source'] or split['index_sha256'] != hashes['index']
            or prep['source_sha256'] != hashes['source'] or prep['split_index_sha256'] != hashes['index']
            or prep['split_manifest_sha256'] != hashes['split_manifest']):
        raise ValueError('Saved input fingerprints do not match manifests')
    if prep['features'] != FEATURES or prep['target'] != 'Class' or prep['test_transformed'] is not False:
        raise ValueError('Unexpected preparation policy')
    project_root = Path(split_manifest).resolve().parents[2]
    for path, expected in prep['helper_sha256'].items():
        if sha256(project_root / path) != expected:
            raise ValueError(f'Preparation helper changed: {path}')
        hashes[path] = expected
    for path in ('scripts/train_comparison.py', 'scripts/mlflow_tracking.py', 'scripts/bart_diagnostics.py'):
        hashes[path] = sha256(project_root / path)
    for package in ('xgboost', 'stochtree'):
        hashes[f'version.{package}'] = importlib.metadata.version(package)
    configurations = json.loads(Path(config_path).read_text(encoding='utf-8'))
    if configurations != CONFIGURATIONS:
        raise ValueError('Only the predeclared configurations are supported')
    data, indices = pd.read_csv(source), pd.read_csv(index)
    validate_split(data, indices)
    return data, indices, configurations, hashes


def _matrix_plot(matrix, path, title):
    fig, ax = plt.subplots(figsize=(4, 4))
    image = ax.imshow(matrix, cmap='Blues')
    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(matrix[row][col]), ha='center', va='center',
                    color='white' if matrix[row][col] > np.max(matrix) / 2 else 'black')
    ax.set(xticks=[0, 1], yticks=[0, 1], xlabel='Predicted class', ylabel='Actual class', title=title)
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run_comparison(data, indices, training_root, configurations, provenance, publish_latest=True,
                   progress_callback=None):
    from project_tools.reproduction.progress import configuration

    def configuration_items():
        for index, (name, config) in enumerate(configurations.items(), 1):
            with configuration(progress_callback, name, config['algorithm'], index, len(configurations)):
                yield name, config

    iterator = configuration_items()
    try:
        return _run_comparison(data, indices, training_root, configurations, provenance,
                               publish_latest=publish_latest, configuration_iterator=iterator)
    finally:
        iterator.close()


def _run_comparison(data, indices, training_root, configurations, provenance, publish_latest=True,
                    configuration_iterator=None):
    """Run all fixed configurations against five saved development folds.

    ``training_root`` owns local SQLite, batches and the success-only pointer.
    ``provenance`` is a JSON-serializable mapping of caller-verified fingerprints.
    Returns the actual summary, paths, run IDs and local tracking information.
    """
    if configurations != CONFIGURATIONS:
        raise ValueError('Only the predeclared configurations are supported')
    data = data.reset_index(drop=True)
    validate_split(data, indices)
    training_root = Path(training_root).resolve()
    batch_id = uuid.uuid4().hex
    batch_dir = training_root / 'batches' / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    tracking = LocalTracking(training_root / 'mlflow')
    ordered = indices.sort_values('row_index').reset_index(drop=True)
    dev = ordered[ordered.partition == 'development']
    # Select only development rows before calling any model-related helper.
    development = data.iloc[dev.row_index.to_numpy()]
    # Solo desarrollo: 30 columnas ordenadas como entrada y Class como etiqueta.
    x, y = select_features(development)
    versions = {'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__,
                'scipy': scipy.__version__, 'scikit-learn': sklearn.__version__,
                 'joblib': joblib.__version__, 'mlflow': mlflow.__version__, 'matplotlib': matplotlib.__version__,
                 'xgboost': importlib.metadata.version('xgboost'), 'stochtree': importlib.metadata.version('stochtree')}
    metadata = {'batch_id': batch_id, 'provenance': provenance, 'versions': versions,
                'features': FEATURES, 'seed': 42, 'n_splits': 5, 'positive_class': 1,
                'std_ddof': 0, 'test_fitted_transformed_or_predicted': False,
                'development_rows': len(dev), 'development_frauds': int(y.sum()),
                'model_kind': 'cv_fold_pipeline_not_final_model', 'configurations': configurations,
                'model_input': 'raw 30 feature columns in listed order',
                 'knn_execution_policy': {'prediction_block_rows': 256, 'native_threadpool_limit': 2},
                 'bart_execution_policy': {'prediction_block_rows': 256, 'native_threadpool_limit': 2,
                                           'folds': 'sequential', 'monitor': 'training only'}}
    (batch_dir / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    summaries, run_ids = [], {}
    metrics = ('accuracy', 'precision', 'recall', 'f1')
    tags = {f'provenance.{key}': str(value) for key, value in provenance.items()}
    tags.update({f'version.{key}': str(value) for key, value in versions.items()})
    # Cada configuración tiene un run padre y cinco ejecuciones hijas.
    for config_id, config in configuration_iterator:
        folds, predictions, children = [], [], []
        with tracking.parent(batch_id, config_id, config['algorithm'], tags) as parent:
            run_ids[config_id] = {'parent': parent.info.run_id, 'children': children}
            sample_pipeline = build_pipeline(config_id)
            params = {key: str(value) for key, value in sample_pipeline.get_params(deep=True).items()
                      if key.startswith(('classifier__', 'scaler__'))}
            params.update({'seed': '42', 'n_splits': '5', 'positive_class': '1', 'std_ddof': '0'})
            if config['algorithm'] == 'knn':
                params.update({'execution_prediction_block_rows': '256', 'execution_native_threadpool_limit': '2'})
            tracking.log_params(params)
            tracking.log_dict(metadata, 'metadata.json')
            # La máscara separa entrenamiento y validación sin incluir test.
            for fold in range(5):
                train_rows = dev.loc[dev.validation_fold != fold, 'row_index'].to_numpy()
                val_rows = dev.loc[dev.validation_fold == fold, 'row_index'].to_numpy()
                # Un escalador y clasificador independientes para este fold.
                pipeline = build_pipeline(config_id)
                fold_dir = batch_dir / config_id / f'fold_{fold}'
                fold_dir.mkdir(parents=True)
                with tracking.child(batch_id, config_id, config['algorithm'], fold, tags) as child:
                    children.append(child.info.run_id)
                    tracking.log_params(params)
                    start = time.perf_counter()
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter('always')
                        with threadpool_limits(limits=2) if config['algorithm'] in ('knn', 'bart') else nullcontext():
                            # Aquí se ajusta el algoritmo elegido con filas de entrenamiento.
                            pipeline.fit(x.loc[train_rows], y.loc[train_rows])
                            elapsed = time.perf_counter() - start
                            prediction_start = time.perf_counter()
                            validation = x.loc[val_rows]
                            # Predicción únicamente sobre las filas del fold de validación.
                            predicted = (predict_knn_blocks(pipeline, validation) if config['algorithm'] in ('knn', 'bart')
                                         else pipeline.predict(validation))
                            prediction_elapsed = time.perf_counter() - prediction_start
                    score = score_predictions(y.loc[val_rows], predicted)
                    scaler = pipeline.named_steps['scaler']
                    detail = {'fold': fold, 'train_rows': len(train_rows), 'validation_rows': len(val_rows),
                              'train_frauds': int(y.loc[train_rows].sum()),
                              'validation_frauds': int(y.loc[val_rows].sum()),
                              'scaler_samples': int(scaler.n_samples_seen_), 'fit_seconds': elapsed,
                              'prediction_seconds': prediction_elapsed,
                              'precision_undefined': score['precision_undefined'],
                              'warning_count': len(caught), **{k: score[k] for k in metrics}}
                    # Detalles específicos de los estimadores ya ajustados.
                    if config['algorithm'] == 'tree':
                        tree = pipeline.named_steps['classifier']
                        detail.update({'learned_depth': tree.get_depth(), 'learned_leaves': tree.get_n_leaves()})
                        tracking.log_metrics({'learned_depth': tree.get_depth(), 'learned_leaves': tree.get_n_leaves()})
                    if config['algorithm'] == 'knn':
                        classifier = pipeline.named_steps['classifier']
                        detail.update({'fit_method': classifier._fit_method,
                                       'effective_metric': classifier.effective_metric_})
                    if config['algorithm'] == 'random_forest':
                        forest = pipeline.named_steps['classifier']
                        depths = [tree.get_depth() for tree in forest.estimators_]
                        detail.update({'learned_tree_count': len(depths),
                                       'learned_depth_min': min(depths), 'learned_depth_max': max(depths),
                                       'learned_depth_mean': float(np.mean(depths))})
                    if config['algorithm'] == 'adaboost':
                        classifier = pipeline.named_steps['classifier']
                        depths = [tree.get_depth() for tree in classifier.estimators_]
                        detail.update({'resolved_estimator_params': classifier.estimator_.get_params(),
                                       'learned_estimator_count': len(depths),
                                        'learned_depth_min': min(depths), 'learned_depth_max': max(depths)})
                    if config['algorithm'] == 'gradient_boosting':
                        classifier = pipeline.named_steps['classifier']
                        detail.update({'default_criterion': classifier.criterion,
                                       'fitted_tree_criterion': classifier.estimators_[0, 0].criterion,
                                       'learned_estimator_count': int(classifier.n_estimators_)})
                    bart_diagnostic = None
                    # Monitor BART con filas de entrenamiento; no demuestra convergencia.
                    if config['algorithm'] == 'bart':
                        with threadpool_limits(limits=2):
                            bart_diagnostic = training_monitor(pipeline, x.loc[train_rows], y.loc[train_rows])
                        if bart_diagnostic['warning']:
                            warnings.warn('BART training monitor split-Rhat exceeds 1.01 or is unavailable; convergence is not established', RuntimeWarning)
                    folds.append(detail)
                    predictions.append(pd.DataFrame({'row_index': val_rows, 'fold': fold,
                                                     'y_true': y.loc[val_rows].to_numpy(), 'y_pred': predicted}))
                    warning_list = [f'{item.category.__name__}: {item.message}' for item in caught]
                    evidence = {**detail, 'confusion_matrix': score['confusion_matrix'],
                                'warnings': warning_list, 'training_rows_sha256': hashlib.sha256(
                                    train_rows.astype('<i8').tobytes()).hexdigest(),
                                'scaler_mean': scaler.mean_.tolist(), 'scaler_variance': scaler.var_.tolist(),
                                 'n_iter': getattr(pipeline.named_steps['classifier'], 'n_iter_', np.array([])).tolist()}
                    if bart_diagnostic is not None:
                        evidence['bart_diagnostics'] = bart_diagnostic
                        if bart_diagnostic['warning']:
                            evidence['warnings'].append('BART split-Rhat exceeds 1.01 or is unavailable; convergence is not established')
                    tracking.log_metrics({f'val_{k}': score[k] for k in metrics})
                    tracking.log_metrics({'fit_seconds': elapsed, 'prediction_seconds': prediction_elapsed})
                    mlflow.set_tag('precision_undefined', str(score['precision_undefined']).lower())
                    mlflow.set_tag('warning_count', str(len(caught)))
                    tracking.log_dict(evidence, 'fold_evidence.json')
                    _matrix_plot(score['confusion_matrix'], fold_dir / 'confusion_matrix.png', f'{config_id} fold {fold}')
                    tracking.log_artifact(fold_dir / 'confusion_matrix.png')
                    # Guarda el pipeline de este fold y copia el artefacto al seguimiento.
                    joblib.dump(pipeline, fold_dir / 'pipeline.pkl')
                    tracking.log_artifact(fold_dir / 'pipeline.pkl', 'model')
                    tracking.log_dict({'versions': versions, 'input_features': FEATURES,
                                       'load': 'joblib.load(model/pipeline.pkl)',
                                       'role': 'cv_fold_not_final_model'}, 'model/requirements.json')
                    del pipeline
            # Parent remains open until its aggregate results have been logged.
            # OOF reúne una predicción de validación por fila de desarrollo.
            oof = pd.concat(predictions, ignore_index=True).sort_values('row_index').reset_index(drop=True)
            if oof.row_index.duplicated().any() or set(oof.row_index) != set(dev.row_index):
                raise ValueError('OOF rows do not cover development exactly once')
            aggregate = score_predictions(oof.y_true, oof.y_pred)
            fold_frame = pd.DataFrame(folds)
            summary = {'config_id': config_id, 'algorithm': config['algorithm'], 'parent_run_id': parent.info.run_id}
            # Media y desviación poblacional entre folds; no hay sexto ajuste.
            for key in metrics:
                summary[f'cv_{key}_mean'] = float(fold_frame[key].mean())
                summary[f'cv_{key}_std'] = float(fold_frame[key].std(ddof=0))
            summaries.append(summary)
            tracking.log_metrics({key: value for key, value in summary.items() if key.startswith('cv_')})
            tracking.log_dict({'confusion_matrix': aggregate['confusion_matrix'],
                               'precision_undefined': aggregate['precision_undefined'],
                               'meaning': 'OOF development only; rows actual, columns predicted'}, 'oof_confusion.json')
            _matrix_plot(aggregate['confusion_matrix'], batch_dir / f'{config_id}_oof_confusion.png', f'{config_id} OOF')
            tracking.log_artifact(batch_dir / f'{config_id}_oof_confusion.png')
            oof.to_csv(batch_dir / f'{config_id}_oof.csv', index=False)
            fold_frame.to_csv(batch_dir / f'{config_id}_folds.csv', index=False)
            tracking.log_artifact(batch_dir / f'{config_id}_folds.csv')
    comparison = pd.DataFrame(summaries)
    comparison.to_csv(batch_dir / 'comparison.csv', index=False)
    for record in run_ids.values():
        parent_run = tracking.client.get_run(record['parent'])
        if parent_run.info.status != 'FINISHED' or len(record['children']) != 5:
            raise RuntimeError('Incomplete MLflow parent; latest pointer was not updated')
        if any(f'cv_{metric}_{suffix}' not in parent_run.data.metrics
               for metric in metrics for suffix in ('mean', 'std')):
            raise RuntimeError('Missing parent metrics; latest pointer was not updated')
        parent_artifacts = {item.path for item in tracking.client.list_artifacts(record['parent'])}
        if not {'metadata.json', 'oof_confusion.json'} <= parent_artifacts:
            raise RuntimeError('Missing parent artifacts; latest pointer was not updated')
        for run_id in record['children']:
            child = tracking.client.get_run(run_id)
            artifacts = {item.path for item in tracking.client.list_artifacts(run_id)}
            models = {item.path for item in tracking.client.list_artifacts(run_id, 'model')}
            if (child.info.status != 'FINISHED' or child.data.tags.get('mlflow.parentRunId') != record['parent']
                    or any(f'val_{metric}' not in child.data.metrics for metric in metrics)
                    or 'fold_evidence.json' not in artifacts
                    or not {'model/pipeline.pkl', 'model/requirements.json'} <= models):
                raise RuntimeError('Incomplete MLflow child; latest pointer was not updated')
    manifest = {**metadata, 'experiment_id': tracking.experiment_id, 'tracking_uri': tracking.uri,
                'artifact_root': tracking.artifact_root.as_uri(), 'run_ids': run_ids,
                'batch_dir': str(batch_dir)}
    (batch_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    pointer = training_root / 'latest_comparison.json'
    # Publicar el lote completo no selecciona un ganador ni ajusta otro modelo.
    if publish_latest:
        temporary = training_root / f'.latest_{batch_id}.tmp'
        temporary.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        temporary.replace(pointer)
    return {'summary': comparison, 'batch_dir': batch_dir, 'run_ids': run_ids,
            'tracking': tracking, 'tracking_uri': tracking.uri, 'experiment_id': tracking.experiment_id,
            'manifest': manifest, 'latest_pointer': pointer}
