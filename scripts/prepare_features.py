"""Prepare one development fold without fitting on validation or test."""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURES = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
TARGET = 'Class'


def select_features(data):
    if not set(FEATURES + [TARGET]).issubset(data.columns) or data.empty:
        raise ValueError('Required feature or target missing, or dataset empty')
    x = data.loc[:, FEATURES].copy()
    y = data[TARGET].copy()
    if not np.isfinite(x.to_numpy(dtype=float)).all() or not y.isin([0, 1]).all():
        raise ValueError('Features must be finite and target must be binary')
    return x, y


def prepare_fold(data, indices, fold):
    if fold not in range(5):
        raise ValueError('Fold must be between 0 and 4')
    needed = {'row_index', 'partition', 'validation_fold', 'group_id'}
    if not needed.issubset(indices.columns) or len(indices) != len(data):
        raise ValueError('Invalid index assignment schema or size')
    if not pd.api.types.is_integer_dtype(indices.row_index) or sorted(indices.row_index.tolist()) != list(range(len(data))):
        raise ValueError('Index assignment must contain every row position exactly once')
    if set(indices.partition) != {'development', 'test'}:
        raise ValueError('Invalid partitions')
    dev = indices.partition == 'development'
    if set(indices.loc[dev, 'validation_fold']) != set(range(5)) or not (indices.loc[~dev, 'validation_fold'] == -1).all():
        raise ValueError('Invalid fold assignment')
    train_rows = indices.loc[dev & (indices.validation_fold != fold), 'row_index'].to_numpy()
    val_rows = indices.loc[dev & (indices.validation_fold == fold), 'row_index'].to_numpy()
    x, y = select_features(data.reset_index(drop=True))
    train = x.iloc[train_rows]
    validation = x.iloc[val_rows]
    scaler = StandardScaler()
    scaler.fit(train)
    if scaler.n_samples_seen_ != len(train) or not np.allclose(scaler.mean_, train.mean().to_numpy()):
        raise ValueError('Scaler statistics do not match training rows')
    training_scaled = pd.DataFrame(scaler.transform(train), index=train.index, columns=FEATURES)
    validation_scaled = pd.DataFrame(scaler.transform(validation), index=validation.index, columns=FEATURES)
    if not np.isfinite(training_scaled.to_numpy()).all() or not np.isfinite(validation_scaled.to_numpy()).all():
        raise ValueError('Non-finite transformed values')
    return {'scaler': scaler, 'training': training_scaled, 'validation': validation_scaled,
            'training_target': y.iloc[train_rows], 'validation_target': y.iloc[val_rows]}
