"""Fit the three frozen classifiers on development only; never access test features."""
import hashlib
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from stage3_comparison.training import build_pipeline


def _json(value):
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return {'__nonfinite_float__': 'nan' if math.isnan(value) else '+inf' if value > 0 else '-inf'}
    return value


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def fit_models(context, protocol, output_dir, *, _pipeline_factory=None):
    """Persist three fresh full-development pipelines and return JSON-safe evidence."""
    root = Path(context['root']).resolve()
    output = Path(output_dir).resolve()
    runs = (root / 'artifacts/final_test/runs').resolve()
    if (not runs.is_relative_to(root) or output.parent != runs or
            not re.fullmatch(r'[0-9a-f]{32}', output.name) or not output.is_dir()):
        raise ValueError('Expected an existing owned evaluation directory')
    features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    data_spec = protocol['data']
    if (data_spec['features'] != features or data_spec['target'] != 'Class' or
            context['provenance']['source'] != data_spec['source_sha256'] or
            context['provenance']['index'] != data_spec['split_index_sha256']):
        raise ValueError('Input identity or features differ from protocol')
    declarations = [
        ('xgb_300_lr005_depth4_001', 'primary', 'xgboost_001', {'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4}),
        ('rf_depth20_003', 'secondary', 'random_forest_001', {'max_depth': 20}),
        ('knn_k3_003', 'secondary', 'knn_001', {'n_neighbors': 3}),
    ]
    models = protocol['models']
    if len(models) != 3:
        raise ValueError('Expected three frozen models')
    for model, (name, role, source, overrides) in zip(models, declarations):
        base = context['configurations'][source]
        expected = dict(base['params'])
        expected.update(overrides)
        if (model['config_id'] != name or model['role'] != role or
                model['algorithm'] != base['algorithm'] or model['params'] != expected):
            raise ValueError('Model differs from frozen source configuration')
    indices = context['indices']
    if (indices['row_index'].duplicated().any() or
            not indices['partition'].isin(['development', 'test']).all()):
        raise ValueError('Invalid partition indices')
    dev = indices.loc[indices['partition'] == 'development'].sort_values('row_index')
    rows = dev['row_index'].to_numpy()
    if (not np.issubdtype(rows.dtype, np.integer) or len(rows) == 0 or
            rows.min() < 0 or rows.max() >= len(context['data'])):
        raise ValueError('Invalid development positions')
    development = context['data'].iloc[rows]
    x = development.loc[:, features]
    y = development['Class']
    counts = {'0': int((y == 0).sum()), '1': int((y == 1).sum())}
    expected_counts = data_spec['counts']['development']
    if (len(rows) != expected_counts['rows'] or counts['1'] != expected_counts['frauds'] or
            sum(counts.values()) != len(rows) or not all(counts.values())):
        raise ValueError('Development labels or counts differ from protocol')
    row_hash = hashlib.sha256(np.asarray(rows, dtype='<i8').tobytes()).hexdigest()
    paths = [output / 'models' / model['config_id'] / 'pipeline.pkl' for model in models]
    if any(not path.resolve().is_relative_to(output) for path in paths):
        raise ValueError('Model path escapes the owned evaluation directory')
    if any(path.exists() for path in paths):
        raise FileExistsError('A model artifact already exists')
    factory = _pipeline_factory or build_pipeline
    pipelines = [factory({'algorithm': model['algorithm'], 'params': dict(model['params'])}) for model in models]
    if len({id(p) for p in pipelines}) != 3 or len({id(p.named_steps['scaler']) for p in pipelines}) != 3 or len({id(p.named_steps['classifier']) for p in pipelines}) != 3:
        raise ValueError('Expected fresh independent pipelines')
    for model, pipeline in zip(models, pipelines):
        actual = pipeline.named_steps['classifier'].get_params()
        if any(key not in actual or actual[key] != value for key, value in model['params'].items()):
            raise ValueError('Classifier parameters differ from protocol')
    mean = x.to_numpy().mean(axis=0)
    variance = x.to_numpy().var(axis=0)
    fitted = {}
    for model, pipeline, path, declaration in zip(models, pipelines, paths, declarations):
        started = datetime.now(timezone.utc).isoformat()
        with threadpool_limits(limits=2):
            before = perf_counter()
            pipeline.fit(x, y)
            seconds = perf_counter() - before
        finished = datetime.now(timezone.utc).isoformat()
        scaler = pipeline.named_steps['scaler']
        if (not np.allclose(scaler.mean_, mean) or not np.allclose(scaler.var_, variance) or
                int(scaler.n_samples_seen_) != len(rows)):
            raise ValueError('Scaler statistics differ from full development')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as stream:
            joblib.dump(pipeline, stream)
        fitted[model['config_id']] = _json({
            'role': model['role'], 'algorithm': model['algorithm'], 'source_config_id': declaration[2],
            'configured_params': model['params'], 'classifier_params': pipeline.named_steps['classifier'].get_params(),
            'feature_names': features, 'n_samples': len(rows), 'label_counts': counts,
            'training_rows_sha256': row_hash, 'scaler_mean': scaler.mean_, 'scaler_variance': scaler.var_,
            'fit_started_utc': started, 'fit_finished_utc': finished, 'fit_seconds': seconds,
            'model_path': path.relative_to(root).as_posix(), 'model_sha256': _sha(path),
        })
    return _json({'models': fitted, 'development_counts': counts, 'development_rows': len(rows),
                  'training_rows_sha256': row_hash, 'feature_names': features,
                  'provenance': context['provenance']})
