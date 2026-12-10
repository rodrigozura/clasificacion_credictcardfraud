"""Validate saved development-fold pipelines without fitting or using test rows.

Call only after the independent metric and path checks have succeeded. Deserializing
joblib files executes pickle code, so inputs must come from the trusted invocation.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    """Normalize declared nested primitive parameters, including numpy scalars."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    return json.loads(json.dumps(value, allow_nan=False))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def validate_models(stage_result, metrics):
    """Replay all non-BART OOF rows and at most 64 rows per class for BART."""
    data = stage_result['context']['data']
    indices = stage_result['context']['indices']
    features = [column for column in data.columns if column != 'Class']
    _require(len(features) == 30 and len(set(features)) == 30, 'Invalid features')
    dev = indices.loc[indices.partition == 'development', ['row_index', 'validation_fold']]
    hashes, count, replayed, bart_replayed = {}, 0, 0, 0
    manifest = stage_result.get('manifest', {})
    declared_hashes = manifest.get('artifact_sha256', {})
    batch = Path(stage_result['batch_dir']).resolve() if 'batch_dir' in stage_result else None
    with threadpool_limits(limits=2):
        for name, evidence in metrics['configurations'].items():
            config = evidence['configuration']
            _require(len(evidence['models']) == 5, 'Expected five fold models')
            hashes[name] = []
            for fold, model_name in enumerate(evidence['models']):
                path = Path(model_name).resolve()
                digest = _sha256(path)
                if batch is not None:
                    _require(path.is_relative_to(batch), 'Model outside batch')
                    relative = path.relative_to(batch).as_posix()
                    if relative in declared_hashes:
                        _require(digest == declared_hashes[relative], 'Model hash mismatch')
                hashes[name].append(digest)
                train = dev.loc[dev.validation_fold != fold, 'row_index'].to_numpy(dtype=int)
                val = dev.loc[dev.validation_fold == fold, 'row_index'].to_numpy(dtype=int)
                by_row = {int(row['row_index']): row for row in evidence['oof'] if row['fold'] == fold}
                _require(len(by_row) == len(val) and set(by_row) == set(val), 'Validation row identity mismatch')
                model = joblib.load(path)
                scaler = classifier = None
                try:
                    _require(list(model.named_steps) == ['scaler', 'classifier'], 'Invalid pipeline structure')
                    scaler = model.named_steps['scaler']
                    classifier = model.named_steps['classifier']
                    _require(type(scaler) is StandardScaler and scaler.with_mean and scaler.with_std,
                             'Invalid scaler')
                    actual = classifier.get_params(deep=True)
                    for key, expected in config['params'].items():
                        _require(key in actual and _json(actual[key]) == _json(expected),
                                 f'Classifier parameter mismatch: {key}')
                    _require(int(scaler.n_samples_seen_) == len(train)
                             and int(scaler.n_features_in_) == len(features)
                             and list(scaler.feature_names_in_) == features, 'Scaler shape or feature order mismatch')
                    train_x = data.iloc[train][features]
                    for actual_value, expected_value, label in (
                        (scaler.mean_, train_x.mean(axis=0).to_numpy(), 'mean'),
                        (scaler.var_, train_x.var(axis=0, ddof=0).to_numpy(), 'variance'),
                    ):
                        _require(np.allclose(actual_value, expected_value, rtol=0, atol=1e-12),
                                 f'Scaler {label} mismatch')
                    selected = val
                    if config['algorithm'] == 'bart':
                        selected = np.concatenate([val[data.iloc[val]['Class'].to_numpy() == label][:64]
                                                   for label in (0, 1)])
                        bart_replayed += len(selected)
                    for start in range(0, len(selected), 256):
                        rows = selected[start:start + 256]
                        predicted = np.asarray(model.predict(data.iloc[rows][features]))
                        expected = np.asarray([by_row[int(row)]['y_pred'] for row in rows], dtype=int)
                        _require(np.array_equal(predicted, expected), 'Saved model predictions mismatch')
                    replayed += len(selected)
                    count += 1
                finally:
                    del model, scaler, classifier
    return {'models_verified': count, 'total_validation_predictions_replayed': replayed,
            'bart_sampled_predictions': bart_replayed, 'model_sha256': hashes,
            'bart_sampling_limit_per_class_per_fold': 64,
            'bart_convergence_verified': False}
