"""Independent, read-only input and historical reference validation for Stage 3."""

import hashlib
import importlib.metadata
import json
import math
import platform
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from rf_xgb_adjustments.training import FEATURES, METRICS, score_predictions, validate_oof
from stage3_comparison.registry import DECLARATIONS, resolve_configurations

ORIGINAL = '28e3a0623b1e48d6b258e16a8f877c50'
ADJUSTED = 'b78542cd6a424e7480d9bd536c6bbed0'
REFERENCES = ('random_forest_001', 'knn_001', 'logistic_001', 'tree_001', 'xgb_300_lr005_001')
PACKAGES = ('numpy', 'pandas', 'scikit-learn', 'scipy', 'joblib', 'threadpoolctl',
            'xgboost', 'mlflow', 'psutil', 'matplotlib', 'stochtree')


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _current_versions():
    return {'python': platform.python_version(),
            **{package: importlib.metadata.version(package) for package in PACKAGES}}


def _provenance_differences(historical, current):
    return {key: {'historical': historical.get(key), 'current': current.get(key)}
            for key in sorted(historical.keys() | current.keys())
            if key not in historical or key not in current or historical[key] != current[key]}


def _validate_reference(folder, name, manifest, expected_params, development, truth, connection):
    """Validate row-level evidence and recorded parameters without loading models."""
    if manifest['configurations'][name]['params'] != expected_params:
        raise ValueError(f'Historical reference parameter mismatch: {name}')
    runs = manifest['run_ids'][name]
    ids = [runs['parent'], *runs['children']]
    if len(runs['children']) != 5 or len(set(ids)) != 6:
        raise ValueError(f'Invalid reference run IDs: {name}')
    for run in ids:
        state = connection.execute('SELECT status FROM runs WHERE run_uuid = ?', (run,)).fetchone()
        params = dict(connection.execute('SELECT key, value FROM params WHERE run_uuid = ?', (run,)))
        if state != ('FINISHED',):
            raise ValueError(f'Invalid reference run state: {name}')
        if any(params.get('classifier__' + key) != str(value) for key, value in expected_params.items()):
            raise ValueError(f'Recorded reference parameter mismatch: {name}')
    oof = pd.read_csv(folder / f'{name}_oof.csv')
    validate_oof(oof, development, truth)
    folds = pd.read_csv(folder / f'{name}_folds.csv').set_index('fold')
    if not folds.index.is_unique or set(folds.index) != set(range(5)):
        raise ValueError(f'Invalid reference folds: {name}')
    for fold, run in enumerate(runs['children']):
        part = oof.loc[oof.fold == fold]
        score = score_predictions(part.y_true, part.y_pred)
        recorded = dict(connection.execute('SELECT key, value FROM latest_metrics WHERE run_uuid = ?', (run,)))
        for metric in METRICS:
            if (not math.isclose(score[metric], float(folds.loc[fold, metric]), rel_tol=1e-10, abs_tol=1e-10)
                    or 'val_' + metric not in recorded
                    or not math.isclose(score[metric], recorded['val_' + metric], rel_tol=1e-10, abs_tol=1e-10)):
                raise ValueError(f'Reference metric mismatch: {name}, fold {fold}, {metric}')
    return runs


def _validate_summary_and_lineage(folder, name, manifest, runs, connection, source_sha):
    comparison = pd.read_csv(folder / 'comparison.csv').set_index('config_id')
    if not comparison.index.is_unique or name not in comparison.index:
        raise ValueError(f'Invalid reference comparison: {name}')
    folds = pd.read_csv(folder / f'{name}_folds.csv')
    metrics = dict(connection.execute('SELECT key, value FROM latest_metrics WHERE run_uuid = ?',
                                      (runs['parent'],)))
    for metric in METRICS:
        key = f'cv_{metric}_mean'
        mean = float(folds[metric].mean())
        if (key not in metrics or not math.isclose(mean, metrics[key], rel_tol=1e-10, abs_tol=1e-10)
                or not math.isclose(mean, float(comparison.loc[name, key]), rel_tol=1e-10, abs_tol=1e-10)):
            raise ValueError(f'Reference summary mismatch: {name}, {metric}')
    for position, run in enumerate([runs['parent'], *runs['children']]):
        tags = dict(connection.execute('SELECT key, value FROM tags WHERE run_uuid = ?', (run,)))
        if tags.get('batch_id') != manifest['batch_id'] or tags.get('config_id') != name:
            raise ValueError(f'Reference run lineage mismatch: {name}')
        if position and (tags.get('mlflow.parentRunId') != runs['parent']
                         or tags.get('fold') != str(position - 1)):
            raise ValueError(f'Reference fold lineage mismatch: {name}')
        if manifest['batch_id'] == ORIGINAL and tags.get('provenance.source') != source_sha:
            raise ValueError(f'Reference source mismatch: {name}')
        if manifest['batch_id'] == ADJUSTED and tags.get('source_batch_id') != ORIGINAL:
            raise ValueError(f'Adjusted source mismatch: {name}')


def _validate_counts(data, indices, split, old):
    if (split['seed'] != 42 or split['fold_count'] != 5 or old['seed'] != 42
            or old['n_splits'] != 5 or old['features'] != FEATURES
            or list(data.columns) != FEATURES + ['Class'] or not data.Class.isin([0, 1]).all()):
        raise ValueError('Unexpected feature, label or split policy')
    if set(indices.partition) != {'development', 'test'}:
        raise ValueError('Unexpected partitions')
    dev = indices.loc[indices.partition == 'development']
    if set(dev.validation_fold) != set(range(5)) or old['development_rows'] != len(dev):
        raise ValueError('Unexpected development rows or folds')
    for partition in ('development', 'test'):
        rows = indices.loc[indices.partition == partition]
        expected = split['outer'][partition]
        if (len(rows) != expected['rows'] or rows.group_id.nunique() != expected['groups']
                or int(data.Class.loc[rows.row_index].sum()) != expected['frauds']):
            raise ValueError(f'Partition counts mismatch: {partition}')
    hashes = {}
    for item in split['folds']:
        fold = item['fold']
        for label, rows in (('training', dev.loc[dev.validation_fold != fold]),
                            ('validation', dev.loc[dev.validation_fold == fold])):
            expected = item[label]
            if (len(rows) != expected['rows'] or rows.group_id.nunique() != expected['groups']
                    or int(data.Class.loc[rows.row_index].sum()) != expected['frauds']):
                raise ValueError(f'Fold counts mismatch: {fold}, {label}')
            if label == 'training':
                hashes[str(fold)] = hashlib.sha256(rows.row_index.to_numpy().astype('<i8').tobytes()).hexdigest()
    if set(hashes) != set(map(str, range(5))):
        raise ValueError('Invalid fold manifest')
    return dev, hashes


def load_stage3_inputs(root=None):
    """Freeze current inputs and verify historical references for a fresh experiment."""
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    scripts = root / 'scripts'
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from train_comparison import load_inputs

    inputs = [root.parent / 'creditcard.csv', root / 'artifacts/splits/academic_indices.csv',
              root / 'artifacts/splits/academic_manifest.json',
              root / 'artifacts/preparation/preparation_manifest.json', root / 'configs/training.json']
    data, indices, original, provenance = load_inputs(*inputs)
    base = root / 'artifacts/training/batches' / ORIGINAL
    adjusted = root / 'artifacts/rf_xgb_adjustments/batches' / ADJUSTED
    old, adjustment = _json(base / 'manifest.json'), _json(adjusted / 'manifest.json')
    if (old['batch_id'] != ORIGINAL or adjustment['batch_id'] != ADJUSTED
            or adjustment['source_batch_id'] != ORIGINAL or old['configurations'] != original
            or any(old['provenance'].get(key) != provenance[key]
                   or adjustment['provenance'].get(key) != provenance[key]
                   for key in ('source', 'index', 'split_manifest', 'preparation_manifest', 'config'))
            or adjustment['reference_runs']['xgboost_001'] != old['run_ids']['xgboost_001']):
        raise ValueError('Historical reference chain mismatch')
    dev, fold_hashes = _validate_counts(data, indices, _json(inputs[2]), old)
    declarations = _json(root / 'rf_xgb_adjustments/configurations.json')
    adjustment_config = adjustment['configurations']['xgb_300_lr005_001']
    declared = declarations['xgb_300_lr005_001']
    if (declared != {'source_config_id': 'xgboost_001', 'overrides': {'n_estimators': 300, 'learning_rate': 0.05}}
            or adjustment_config['source_config_id'] != declared['source_config_id']
            or adjustment_config['overrides'] != declared['overrides']
            or adjustment_config['algorithm'] != original['xgboost_001']['algorithm']
            or adjustment_config['params'] != {**original['xgboost_001']['params'], **declared['overrides']}):
        raise ValueError('Adjusted reference lineage mismatch')
    configurations = resolve_configurations(root)
    if set(configurations) != set(DECLARATIONS):
        raise ValueError('Invalid Stage 3 configuration registry')
    reference_params = {name: old['configurations'][name]['params'] for name in REFERENCES[:-1]}
    reference_params[REFERENCES[-1]] = adjustment_config['params']
    for name, (reference, parameter, value) in DECLARATIONS.items():
        source = 'xgboost_001' if reference == REFERENCES[-1] else reference
        if (configurations[name]['params'] != {**reference_params[reference], parameter: value}
                or configurations[name]['reference'] != reference or configurations[name]['source'] != source
                or configurations[name]['algorithm'] != original[source]['algorithm']):
            raise ValueError(f'Stage 3 reference parameter mismatch: {name}')

    database = root / 'artifacts/training/mlflow/mlflow.db'
    connection = sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)
    reference_runs, references = {}, {}
    try:
        # Check the original XGBoost run chain as well as the five direct references.
        original_xgb = _validate_reference(base, 'xgboost_001', old, original['xgboost_001']['params'], dev, data.Class, connection)
        _validate_summary_and_lineage(base, 'xgboost_001', old, original_xgb, connection, provenance['source'])
        for name in REFERENCES:
            folder, manifest = (adjusted, adjustment) if name == REFERENCES[-1] else (base, old)
            reference_runs[name] = _validate_reference(folder, name, manifest, reference_params[name], dev, data.Class, connection)
            _validate_summary_and_lineage(folder, name, manifest, reference_runs[name], connection, provenance['source'])
            references[name] = str(folder / f'{name}_oof.csv')
    finally:
        connection.close()
    all_runs = [run for entry in [original_xgb, *reference_runs.values()]
                for run in [entry['parent'], *entry['children']]]
    if len(all_runs) != len(set(all_runs)):
        raise ValueError('Reference run IDs are not unique')
    saved_folds = pd.read_csv(adjusted / 'xgb_300_lr005_001_folds.csv').set_index('fold')
    if any(saved_folds.loc[int(fold), 'training_rows_sha256'] != digest for fold, digest in fold_hashes.items()):
        raise ValueError('Historical training row hash mismatch')
    for filename in ('xgb_300_lr005_001_oof.csv', 'xgb_300_lr005_001_folds.csv', 'comparison.csv'):
        path = adjusted / filename
        if _hash(path) != adjustment['artifact_sha256'][path.name]:
            raise ValueError('Historical reference artifact hash mismatch')

    paths = inputs + [base / 'manifest.json', adjusted / 'manifest.json',
                      root / 'rf_xgb_adjustments/configurations.json']
    for folder in (root / 'stage3_comparison', scripts, root / 'rf_xgb_adjustments'):
        paths.extend(folder.glob('*.py'))
    paths.extend(root.glob('configs/*.json'))
    paths.extend(root.glob('*.ipynb'))
    paths.append(root / 'requirements.txt')
    for name in (*REFERENCES, 'xgboost_001'):
        folder = adjusted if name == REFERENCES[-1] else base
        paths.extend(folder / f'{name}_{suffix}.csv' for suffix in ('oof', 'folds'))
        paths.append(folder / 'comparison.csv')
    paths.extend(root.glob('artifacts/training/latest*.json'))
    paths.extend(root.glob('artifacts/rf_xgb_adjustments/latest*.json'))
    snapshot = {str(path.resolve()): _hash(path) for path in sorted(set(paths))}
    versions = _current_versions()
    historical_versions = old['versions']
    return {'root': str(root), 'data': data, 'indices': indices, 'source_batch_id': ORIGINAL,
            'configurations': configurations, 'references': references, 'reference_runs': reference_runs,
            'provenance': provenance, 'versions': versions, 'source_snapshot': snapshot,
            'historical_provenance': old['provenance'], 'historical_versions': historical_versions,
            'provenance_differences': _provenance_differences(old['provenance'], provenance),
            'version_differences': _provenance_differences(historical_versions, versions),
            'current_source_identity': snapshot, 'fold_training_row_sha256': fold_hashes}
