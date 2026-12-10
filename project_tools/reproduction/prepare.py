"""Build the split and fold-preparation manifests without executing notebooks."""
import hashlib
import json
from pathlib import Path
import sys

from project_tools.reproduction.preflight import EXPECTED_CSV_SHA256, sha256

FILES = ('artifacts/splits/academic_indices.csv', 'artifacts/splits/academic_manifest.json',
         'artifacts/preparation/preparation_manifest.json')
HELPERS = ('scripts/prepare_features.py', 'scripts/academic_split.py',
           'scripts/execute_eda.py', 'scripts/execute_preparation.py')


def prerequisite_status(root):
    paths = [Path(root) / name for name in FILES]
    for parent in (Path(root) / 'artifacts', *(path.parent for path in paths)):
        if parent.is_symlink():
            raise ValueError('Preparation prerequisite directory cannot be a symbolic link')
    present = [path.exists() or path.is_symlink() for path in paths]
    if any(present) and not all(present):
        raise ValueError('Partial preparation prerequisites exist; refusing to overwrite')
    if all(present) and any(not path.is_file() or path.is_symlink() for path in paths):
        raise ValueError('Invalid preparation prerequisite path')
    return 'existing' if all(present) else 'absent'


def _json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False) + '\n').encode('utf-8')


def _summaries(data, indices):
    from scripts.prepare_features import prepare_fold
    summaries = []
    for fold in range(5):
        prepared = prepare_fold(data, indices, fold)
        train = prepared['training']
        validation = prepared['validation']
        summaries.append({'fold': fold, 'train_rows': len(train), 'validation_rows': len(validation),
                          'train_frauds': int(prepared['training_target'].sum()),
                          'validation_frauds': int(prepared['validation_target'].sum()),
                          'scaler_samples': int(prepared['scaler'].n_samples_seen_),
                          'max_media_train': float(train.mean().abs().max()),
                          'training_rows_sha256': hashlib.sha256(train.index.to_numpy().astype('<i8').tobytes()).hexdigest()})
    return summaries


def prepare(root):
    import matplotlib
    import numpy as np
    import pandas as pd
    import sklearn
    from scripts.academic_split import FOLDS, GROUP_COLUMNS, SEED, make_split, split_statistics, validate_split
    from scripts.prepare_features import FEATURES, TARGET, select_features

    root = Path(root).resolve()
    status = prerequisite_status(root)
    source = root.parent / 'creditcard.csv'
    source_hash = sha256(source)
    if source_hash != EXPECTED_CSV_SHA256:
        raise ValueError('CSV checksum does not match the original dataset')
    data = pd.read_csv(source)
    if list(data.columns) != FEATURES + [TARGET]:
        raise ValueError('Unexpected CSV schema')
    select_features(data)
    paths = [root / name for name in FILES]
    indices = pd.read_csv(paths[0]) if status == 'existing' else make_split(data)
    validate_split(data, indices)
    if status == 'existing' and not indices.equals(make_split(data)):
        raise ValueError('Existing indices do not match the deterministic split')
    outer, folds = split_statistics(data, indices)
    versions = {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__,
                'scikit_learn': sklearn.__version__, 'matplotlib': matplotlib.__version__}
    index_bytes = indices.to_csv(index=False, lineterminator='\n').encode('utf-8')
    index_hash = sha256(paths[0]) if status == 'existing' else hashlib.sha256(index_bytes).hexdigest()
    split = {'source_path': '../creditcard.csv', 'source_sha256': source_hash, 'index_path': FILES[0],
             'index_sha256': index_hash, **versions, 'seed': SEED, 'group_columns': GROUP_COLUMNS,
             'outer_policy': 'first of five folds is test', 'fold_count': FOLDS, 'outer': outer, 'folds': folds}
    if status == 'existing':
        split_bytes = paths[1].read_bytes()
        saved = json.loads(split_bytes)
        for key in ('source_path', 'source_sha256', 'index_path', 'index_sha256', 'seed', 'group_columns',
                    'outer_policy', 'fold_count', 'outer', 'folds'):
            if saved.get(key) != split[key]:
                raise ValueError(f'Existing split manifest differs: {key}')
    else:
        split_bytes = _json_bytes(split)
    prep = {'features': FEATURES, 'target': TARGET,
            'scaler': {'name': 'StandardScaler', 'with_mean': True, 'with_std': True},
            'source_sha256': source_hash, 'split_index_sha256': index_hash,
            'split_manifest_sha256': hashlib.sha256(split_bytes).hexdigest(),
            'helper_sha256': {name: sha256(root / name) for name in HELPERS},
            'versions': versions, 'folds': _summaries(data, indices), 'test_transformed': False}
    if sha256(source) != source_hash:
        raise ValueError('CSV changed during preparation')
    if status == 'existing':
        saved = json.loads(paths[2].read_text(encoding='utf-8'))
        for key in prep:
            if key != 'versions' and saved.get(key) != prep[key]:
                raise ValueError(f'Existing preparation manifest differs: {key}')
    else:
        for path, content in zip(paths, (index_bytes, split_bytes, _json_bytes(prep))):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(content)
    return {'status': status, 'hashes': {name: sha256(root / name) for name in FILES}}
