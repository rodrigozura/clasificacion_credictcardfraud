"""Replay verified saved fold models without fitting or using reserved rows."""

import hashlib
from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from rf_xgb_adjustments.training import FEATURES
from stage3_comparison.training import BoundedPredictionPipeline, build_pipeline


def audit_models(context, data, indices):
    """Replay the models identified by a successful audit_records result."""
    manifest = context['manifest']
    batch = Path(manifest['batch_dir']).resolve()
    dev = indices.loc[indices.partition == 'development', ['row_index', 'validation_fold']]
    max_mean_error = max_variance_error = 0.0
    count = 0
    with threadpool_limits(limits=2):
        for name, config in manifest['configurations'].items():
            verified = context['records'][name]
            expected = build_pipeline(config)
            for fold, record in enumerate(verified['folds']):
                train = dev.loc[dev.validation_fold != fold, 'row_index'].to_numpy()
                val = dev.loc[dev.validation_fold == fold, 'row_index'].to_numpy()
                digest = hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
                if digest != record['training_rows_sha256']:
                    raise ValueError('Training row hash mismatch')
                model_path = (batch / manifest['results'][name]['models'][fold]['path']).resolve()
                if not model_path.is_relative_to(batch):
                    raise ValueError('Invalid model path')
                model = joblib.load(model_path)
                if type(model) is not BoundedPredictionPipeline or list(model.named_steps) != ['scaler', 'classifier']:
                    raise ValueError('Unexpected pipeline structure')
                scaler = model.named_steps['scaler']
                if (type(scaler) is not type(expected.named_steps['scaler']) or
                        type(model.named_steps['classifier']) is not type(expected.named_steps['classifier'])):
                    raise ValueError('Unexpected pipeline estimator')
                params = {key: str(value) for key, value in model.get_params(deep=True).items()}
                expected_params = {key: str(value) for key, value in expected.get_params(deep=True).items()}
                if params != record['get_params'] or params != expected_params:
                    raise ValueError('Saved model parameters mismatch')
                train_x = data.loc[train, FEATURES]
                if (list(scaler.feature_names_in_) != FEATURES or
                        int(scaler.n_samples_seen_) != len(train)):
                    raise ValueError('Scaler feature order or sample count mismatch')
                mean = train_x.mean(axis=0).to_numpy()
                variance = train_x.var(axis=0, ddof=0).to_numpy()
                for actual, saved, calculated, label in (
                    (scaler.mean_, record['scaler_mean'], mean, 'mean'),
                    (scaler.var_, record['scaler_variance'], variance, 'variance'),
                ):
                    if (not np.allclose(actual, saved, rtol=1e-10, atol=1e-10) or
                            not np.allclose(actual, calculated, rtol=1e-10, atol=1e-10)):
                        raise ValueError(f'Scaler {label} mismatch')
                max_mean_error = max(max_mean_error, float(np.max(np.abs(scaler.mean_ - mean))))
                max_variance_error = max(max_variance_error, float(np.max(np.abs(scaler.var_ - variance))))
                by_row = {row['row_index']: row for row in verified['oof'] if row['fold'] == fold}
                if set(by_row) != set(val):
                    raise ValueError('Validation row identity mismatch')
                predicted = model.predict(data.loc[val, FEATURES])
                if not np.array_equal(predicted, [by_row[row]['y_pred'] for row in val]):
                    raise ValueError('Saved model predictions mismatch')
                count += 1
    if count != 35:
        raise ValueError('Expected 35 saved models')
    return {'models': count, 'max_mean_error': max_mean_error, 'max_variance_error': max_variance_error}
