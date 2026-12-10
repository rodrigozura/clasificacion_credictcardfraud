"""Conservative grouped academic holdout and development folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

GROUP_COLUMNS = [f'V{i}' for i in range(1, 29)] + ['Amount']
SEED = 42
FOLDS = 5


def build_groups(data):
    required = GROUP_COLUMNS + ['Class']
    if not set(required).issubset(data.columns) or data.empty:
        raise ValueError('Missing grouping columns or empty data')
    if data[required].isna().any().any():
        raise ValueError('Grouping columns and target must be non-null')
    if set(data['Class'].unique()) != {0, 1}:
        raise ValueError('Target must contain both binary classes')
    groups = data.groupby(GROUP_COLUMNS, sort=False).ngroup().to_numpy(dtype=np.int64)
    labels = pd.DataFrame({'group': groups, 'target': data['Class'].to_numpy()})
    conflicts = (labels.groupby('group')['target'].nunique() > 1).sum()
    if conflicts:
        raise ValueError(f'{conflicts} groups have conflicting target labels')
    return groups


def make_split(data):
    groups = build_groups(data)
    target = data['Class'].to_numpy()
    rows = np.arange(len(data))
    outer = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    development, test = next(outer.split(rows, target, groups))
    result = pd.DataFrame({'row_index': rows, 'partition': 'development',
                           'validation_fold': -1, 'group_id': groups})
    result.loc[test, 'partition'] = 'test'
    inner = StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (_, validation) in enumerate(inner.split(development, target[development], groups[development])):
        result.loc[development[validation], 'validation_fold'] = fold
    validate_split(data, result, expected_groups=groups)
    return result


def validate_split(data, indices, expected_groups=None):
    columns = ['row_index', 'partition', 'validation_fold', 'group_id']
    if list(indices.columns) != columns or len(indices) != len(data):
        raise ValueError('Index schema or row count mismatch')
    for name in ['row_index', 'validation_fold', 'group_id']:
        if not pd.api.types.is_integer_dtype(indices[name]):
            raise ValueError(f'{name} must be integer')
    if sorted(indices.row_index.tolist()) != list(range(len(data))):
        raise ValueError('Row positions must cover the input exactly once')
    ordered = indices.sort_values('row_index').reset_index(drop=True)
    groups = build_groups(data) if expected_groups is None else expected_groups
    if not np.array_equal(ordered.group_id.to_numpy(), groups):
        raise ValueError('Group identifiers do not match the source')
    if set(ordered.partition) != {'development', 'test'}:
        raise ValueError('Both partitions are required')
    dev = ordered.partition == 'development'
    if not (ordered.loc[~dev, 'validation_fold'] == -1).all():
        raise ValueError('Test rows must not have a validation fold')
    if set(ordered.loc[dev, 'validation_fold']) != set(range(FOLDS)):
        raise ValueError('Development must have all five validation folds')
    if set(ordered.loc[dev, 'group_id']) & set(ordered.loc[~dev, 'group_id']):
        raise ValueError('Outer partitions share groups')
    target = data['Class'].to_numpy()
    def check_classes(mask):
        if set(target[mask]) != {0, 1}:
            raise ValueError('Each train, validation and test set needs both classes')
    check_classes(dev.to_numpy())
    check_classes((~dev).to_numpy())
    for fold in range(FOLDS):
        validation = dev & (ordered.validation_fold == fold)
        training = dev & (ordered.validation_fold != fold)
        if set(ordered.loc[validation, 'group_id']) & set(ordered.loc[training, 'group_id']):
            raise ValueError(f'Fold {fold} shares groups')
        check_classes(validation.to_numpy())
        check_classes(training.to_numpy())


def describe_rows(data, indices, mask):
    selected = indices.loc[mask]
    sample = data.iloc[selected.row_index.to_numpy()]
    return {'rows': int(len(selected)), 'groups': int(selected.group_id.nunique()),
            'frauds': int(sample.Class.sum()), 'fraud_rate': float(sample.Class.mean()),
            'time_min': float(sample.Time.min()), 'time_max': float(sample.Time.max())}


def split_statistics(data, indices):
    dev = indices.partition == 'development'
    outer = {name: describe_rows(data, indices, mask) for name, mask in
             [('development', dev), ('test', ~dev)]}
    folds = []
    for fold in range(FOLDS):
        validation = dev & (indices.validation_fold == fold)
        training = dev & (indices.validation_fold != fold)
        folds.append({'fold': fold, 'training': describe_rows(data, indices, training),
                      'validation': describe_rows(data, indices, validation)})
    return outer, folds
