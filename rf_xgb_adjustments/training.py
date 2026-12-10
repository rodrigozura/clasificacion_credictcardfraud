"""Development-only RF/XGBoost fold primitives.

This module is deliberately not an executable production runner. Batch tracking,
reference lineage verification and publication must be implemented before use
with real data.
"""
import time
import warnings
import hashlib
from contextlib import nullcontext

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


METRICS = ('accuracy', 'precision', 'recall', 'f1')
FEATURES = ['Time', *[f'V{i}' for i in range(1, 29)], 'Amount']


def build_pipeline(config):
    """Create a fresh scaler and an estimator from a resolved configuration."""
    # La configuración elige la clase; ambos algoritmos comparten el mismo bucle.
    constructors = {'random_forest': RandomForestClassifier, 'xgboost': XGBClassifier}
    if config['algorithm'] not in constructors:
        raise ValueError('Only random forest and XGBoost are supported')
    # Objetos nuevos por fold con los parámetros fijos resueltos.
    return Pipeline([('scaler', StandardScaler()),
                     ('classifier', constructors[config['algorithm']](**config['params']))])


def score_predictions(y_true, y_pred):
    truth, prediction = np.asarray(y_true), np.asarray(y_pred)
    if (truth.ndim != 1 or prediction.ndim != 1 or len(truth) == 0
            or len(truth) != len(prediction) or not np.isin(truth, [0, 1]).all()
            or not np.isin(prediction, [0, 1]).all()):
        raise ValueError('Expected equally sized nonempty binary label arrays')
    # Métricas de fraude (clase 1); precisión indefinida se marca y vale cero.
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, prediction, pos_label=1, average='binary', zero_division=0)
    return {'accuracy': float(accuracy_score(truth, prediction)), 'precision': float(precision),
            'recall': float(recall), 'f1': float(f1),
            'precision_undefined': bool(not np.any(prediction == 1)),
            'confusion_matrix': confusion_matrix(truth, prediction, labels=[0, 1]).tolist()}


def summarize_folds(folds):
    if len(folds) != 5:
        raise ValueError('Exactly five folds are required')
    # Resume cada una de las cuatro métricas sobre los cinco folds; ddof=0 usa desviación poblacional.
    result = {}
    for metric in METRICS:
        values = np.asarray([fold[metric] for fold in folds], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError('Fold metrics must be finite')
        result[f'cv_{metric}_mean'] = float(values.mean())
        result[f'cv_{metric}_std'] = float(values.std(ddof=0))
    return result


def validate_oof(oof, development, truth):
    """Reject missing, duplicate, misassigned, or mislabeled OOF predictions."""
    if development.row_index.duplicated().any() or oof.row_index.duplicated().any():
        raise ValueError('Duplicate row indices')
    # OOF debe contener cada fila de desarrollo una vez, con fold y etiqueta correctos.
    expected = development.set_index('row_index').sort_index()
    actual = oof.set_index('row_index').sort_index()
    if not actual.index.equals(expected.index):
        raise ValueError('OOF rows must match development exactly')
    if not np.array_equal(actual['fold'].to_numpy(), expected.validation_fold.to_numpy()):
        raise ValueError('OOF fold mismatch')
    if not np.array_equal(actual.y_true.to_numpy(), truth.loc[actual.index].to_numpy()):
        raise ValueError('OOF truth mismatch')
    score_predictions(actual.y_true, actual.y_pred)


def fit_development_folds(data, indices, config, pipeline_factory=build_pipeline, *,
                          fold_context=None, fold_sink=None, retain_pipelines=True):
    """Fit five independent pipelines, selecting development rows before any fit.

    Returns in-memory evidence only. This primitive does not publish results or
    establish production input provenance or reference-batch identity.
    """
    if not data.index.equals(pd.RangeIndex(len(data))):
        raise ValueError('Data must use positional row indices')
    if indices.row_index.duplicated().any() or set(indices.row_index) != set(data.index):
        raise ValueError('Split indices must cover source exactly once')
    if not set(indices.partition).issubset({'development', 'test'}):
        raise ValueError('Unknown partition')
    # Excluir test antes de crear las matrices usadas por el modelo.
    dev = indices.loc[indices.partition == 'development', ['row_index', 'validation_fold']].copy()
    if set(dev.validation_fold) != set(range(5)):
        raise ValueError('Exactly five development folds are required')
    development = data.loc[dev.row_index, FEATURES + ['Class']]
    x, y = development[FEATURES], development['Class']
    if not np.isin(y, [0, 1]).all():
        raise ValueError('Expected binary development labels')
    folds, predictions, pipelines = [], [], []
    # Las máscaras complementarias no comparten filas; contexto y callback registran cada fold.
    for fold in range(5):
        train = dev.loc[dev.validation_fold != fold, 'row_index'].to_numpy()
        val = dev.loc[dev.validation_fold == fold, 'row_index'].to_numpy()
        pipeline = pipeline_factory(config)
        with fold_context(fold) if fold_context else nullcontext() as active_run:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                start = time.perf_counter()
                # Ajusta escalador y clasificador solo con las filas de entrenamiento.
                pipeline.fit(x.loc[train], y.loc[train])
                fit_seconds = time.perf_counter() - start
                start = time.perf_counter()
                # Predice únicamente las filas de validación de este fold.
                predicted = pipeline.predict(x.loc[val])
                prediction_seconds = time.perf_counter() - start
            score = score_predictions(y.loc[val], predicted)
            # Registra métricas, advertencias y estadísticas del escalador entrenado.
            scaler = pipeline.named_steps['scaler']
            info = {'fold': fold, 'train_rows': len(train), 'validation_rows': len(val),
                    'train_frauds': int(y.loc[train].sum()), 'validation_frauds': int(y.loc[val].sum()),
                    'training_rows_sha256': hashlib.sha256(train.astype('<i8').tobytes()).hexdigest(),
                    'fit_seconds': fit_seconds, 'prediction_seconds': prediction_seconds,
                    'scaler_samples': int(scaler.n_samples_seen_), 'scaler_mean': scaler.mean_.tolist(),
                    'scaler_variance': scaler.var_.tolist(), 'warnings': [
                        {'category': item.category.__name__, 'message': str(item.message)} for item in caught],
                    **score}
            part = pd.DataFrame({'row_index': val, 'fold': fold,
                                 'y_true': y.loc[val].to_numpy(), 'y_pred': predicted})
            if fold_sink:
                fold_sink(pipeline, info, part, active_run)
            folds.append(info)
            predictions.append(part)
            if retain_pipelines:
                pipelines.append(pipeline)
    # OOF reúne predicciones de validación, no un modelo promediado ni resultados de test.
    oof = pd.concat(predictions, ignore_index=True).sort_values('row_index').reset_index(drop=True)
    validate_oof(oof, dev, y)
    return {'folds': folds, 'oof': oof, 'summary': summarize_folds(folds),
            'oof_score': score_predictions(oof.y_true, oof.y_pred), 'pipelines': pipelines}
