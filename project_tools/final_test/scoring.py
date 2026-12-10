"""One-shot scoring of the three already fitted full-development pipelines."""
import hashlib
import json
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from project_tools.final_test.fitting import _sha
from project_tools.final_test.protocol import protocol_digest
from rf_xgb_adjustments.training import score_predictions


def evaluate_models(context, protocol, fit_bundle, output_dir, receipt, evaluation_id,
                    owner_nonce, *, _tracking_factory=None):
    """Score each frozen model once; receipt transitions belong to the caller."""
    root = Path(context['root']).resolve()
    output = Path(output_dir).resolve()
    owned = (root / 'artifacts/final_test/runs' / evaluation_id).resolve()
    state = receipt._validate(protocol, evaluation_id, owner_nonce)
    if (state['status'] != 'consumed' or not state['test_consumed'] or
            output != owned or output.parent != (root / 'artifacts/final_test/runs').resolve() or
            not output.is_dir()):
        raise ValueError('Expected consumed receipt and owned evaluation directory')
    digest = protocol_digest(protocol)
    specs = protocol['models']
    expected_ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
    if ([m['config_id'] for m in specs] != expected_ids or
            [m['role'] for m in specs] != ['primary', 'secondary', 'secondary'] or
            set(fit_bundle['models']) != set(expected_ids)):
        raise ValueError('Expected exactly the three frozen models')
    data_spec = protocol['data']
    features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    if (data_spec['features'] != features or data_spec['target'] != 'Class' or
            context['provenance']['source'] != data_spec['source_sha256'] or
            context['provenance']['index'] != data_spec['split_index_sha256'] or
            fit_bundle['provenance'] != context['provenance'] or
            fit_bundle['feature_names'] != features):
        raise ValueError('Input identity or features differ from protocol')
    indices = context['indices']
    if indices['row_index'].duplicated().any() or not indices['partition'].isin(['development', 'test']).all():
        raise ValueError('Invalid partition indices')
    dev = indices.loc[indices['partition'] == 'development', 'row_index'].sort_values().to_numpy()
    test = indices.loc[indices['partition'] == 'test', 'row_index'].sort_values().to_numpy()
    if (not np.issubdtype(dev.dtype, np.integer) or not np.issubdtype(test.dtype, np.integer) or
            not len(dev) or not len(test) or min(dev.min(), test.min()) < 0 or
            max(dev.max(), test.max()) >= len(context['data']) or np.intersect1d(dev, test).size):
        raise ValueError('Invalid or overlapping row positions')
    row_hash = hashlib.sha256(np.asarray(dev, dtype='<i8').tobytes()).hexdigest()
    dev_labels = context['data'].iloc[dev]['Class']
    truth = context['data'].iloc[test]['Class'].to_numpy()
    for labels, name in ((dev_labels, 'development'), (truth, 'test')):
        counts = data_spec['counts'][name]
        if (len(labels) != counts['rows'] or int(np.sum(np.asarray(labels) == 1)) != counts['frauds'] or
                not np.isin(labels, [0, 1]).all()):
            raise ValueError('Label counts differ from protocol')
    if fit_bundle['development_rows'] != len(dev) or fit_bundle['training_rows_sha256'] != row_hash:
        raise ValueError('Development identity mismatch')
    declarations = [('xgboost_001', {'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4}),
                    ('random_forest_001', {'max_depth': 20}), ('knn_001', {'n_neighbors': 3})]
    paths, pipelines = {}, []
    for spec, (source, overrides) in zip(specs, declarations):
        config = spec['config_id']
        info = fit_bundle['models'][config]
        base = context['configurations'][source]
        expected_params = {**base['params'], **overrides}
        if (spec['algorithm'] != base['algorithm'] or spec['params'] != expected_params or
                info['source_config_id'] != source or info['classifier_params'] != spec['params'] and
                any(info['classifier_params'].get(k) != v for k, v in spec['params'].items())):
            raise ValueError('Model configuration differs from frozen source')
        path = (root / info['model_path']).resolve()
        expected = output / 'models' / config / 'pipeline.pkl'
        if (path != expected or state['models'][config] != info['model_path'] or
                info['model_sha256'] != _sha(path) or info['role'] != spec['role'] or
                info['algorithm'] != spec['algorithm'] or info['configured_params'] != spec['params'] or
                info['feature_names'] != features or info['n_samples'] != len(dev) or
                info['training_rows_sha256'] != row_hash):
            raise ValueError('Fitted model evidence mismatch')
        pipeline = joblib.load(path)
        params = pipeline.named_steps['classifier'].get_params()
        scaler = pipeline.named_steps['scaler']
        if (any(params.get(k) != v for k, v in spec['params'].items()) or
                int(scaler.n_samples_seen_) != len(dev)):
            raise ValueError('Fitted pipeline differs from protocol')
        pipelines.append(pipeline)
        paths[config] = path
    # This file is never removed, including after a partial or failed prediction.
    with (output / 'predictions_started.json').open('x', encoding='utf-8') as marker:
        json.dump({'evaluation_id': evaluation_id, 'protocol_digest': digest}, marker)
    if _tracking_factory is None:
        from scripts.mlflow_tracking import LocalTracking
        _tracking_factory = LocalTracking
    tracker = _tracking_factory(output / 'mlflow', experiment_name='creditcardfraud_final_test')
    x_test = context['data'].iloc[test].loc[:, features]
    summary, confusion, results = [], [], {}
    for spec, pipeline in zip(specs, pipelines):
        config = spec['config_id']
        info = fit_bundle['models'][config]
        evidence = spec['selection_evidence']
        tags = {'stage': 'final_test', 'role': spec['role'], 'fit_scope': 'all_development',
                'evaluation_id': evaluation_id, 'protocol_sha256': digest,
                'source_cv_batch_id': evidence['batch_id'], 'source_cv_parent_id': evidence['parent_id'],
                'source_definition': 'historical configuration; newly fitted full-development model'}
        model_dir = output / 'results' / config
        model_dir.mkdir(parents=True, exist_ok=False)
        with tracker.parent(evaluation_id, config, spec['algorithm'], tags=tags) as run:
            with threadpool_limits(limits=2):
                before = perf_counter()
                prediction = pipeline.predict(x_test)
                seconds = perf_counter() - before
            metrics = score_predictions(truth, prediction)
            cm = metrics['confusion_matrix']
            pred_path = model_dir / 'predictions.csv'
            pd.DataFrame({'row_index': test, 'y_true': truth, 'y_pred': prediction}).to_csv(pred_path, index=False)
            metrics_path, cm_path, params_path = (model_dir / n for n in ('metrics.json', 'confusion.json', 'params.json'))
            for path, value in ((metrics_path, metrics), (cm_path, {'labels': [0, 1], 'positive_class': 1, 'matrix': cm}),
                                (params_path, spec['params'])):
                path.write_text(json.dumps(value, sort_keys=True, allow_nan=False), encoding='utf-8')
            row = {'config_id': config, 'role': spec['role'], 'algorithm': spec['algorithm'],
                   **{'test_' + k: metrics[k] for k in ('recall', 'precision', 'f1', 'accuracy')},
                   'fit_seconds': info['fit_seconds'], 'prediction_seconds': seconds,
                   'cv_f1_mean': evidence['cv_mean']['f1'], 'development_rows': len(dev), 'test_rows': len(test)}
            matrix = {'config_id': config, 'role': spec['role'], 'tn': cm[0][0], 'fp': cm[0][1],
                      'fn': cm[1][0], 'tp': cm[1][1]}
            tracker.log_params({**spec['params'], 'training_scope': 'all_development', 'n_features': len(features),
                                'development_rows': len(dev), 'test_rows': len(test)})
            tracker.log_metrics({**{k: row[k] for k in ('test_recall', 'test_precision', 'test_f1', 'test_accuracy',
                                                       'fit_seconds', 'prediction_seconds')},
                                 **{k: matrix[k] for k in ('tn', 'fp', 'fn', 'tp')}})
            for path in (params_path, pred_path, cm_path, metrics_path):
                tracker.log_artifact(path)
            tracker.log_artifact(paths[config], artifact_path='model')
            results[config] = {'run_id': run.info.run_id, 'model_path': info['model_path'],
                               'model_sha256': info['model_sha256'],
                               **{p.stem + '_path': p.relative_to(root).as_posix() for p in (pred_path, metrics_path, cm_path, params_path)},
                               **{p.stem + '_sha256': _sha(p) for p in (pred_path, metrics_path, cm_path, params_path)}}
        summary.append(row)
        confusion.append(matrix)
    result_path = output / 'result.json'
    result = {'status': 'evaluated', 'evaluation_id': evaluation_id, 'protocol_digest': digest,
              'dataset_identity': context['provenance'], 'summary': summary, 'confusion': confusion,
              'models': results, 'paths': {'result': result_path.relative_to(root).as_posix(),
              'predictions': {k: v['predictions_path'] for k, v in results.items()},
              'results': {k: v['metrics_path'] for k, v in results.items()}}}
    with result_path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
    return result
