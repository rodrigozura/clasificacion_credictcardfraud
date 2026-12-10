"""Read-only metadata and resource checks; never start training."""
import importlib.metadata
import json
import math
import os
from pathlib import Path
import runpy
import shutil


def collect_preflight(root, timeout_hours=4):
    root = Path(root).resolve()
    errors, warnings, versions, resources, paths = [], [], {}, {}, {}
    result = {'ready': False, 'errors': errors, 'warnings': warnings, 'versions': versions,
              'resources': resources, 'paths': paths,
              'plan': {'stage_configurations': [9, 6, 7], 'unique_parameter_sets': 20,
                       'folds': 5, 'features': 30, 'fits': 110, 'new_runs': 132,
                       'timeout_hours_per_stage': None, 'training_started': False}}
    if isinstance(timeout_hours, bool) or not isinstance(timeout_hours, (int, float)) or not math.isfinite(timeout_hours) or timeout_hours <= 0:
        errors.append('Stage timeout must be a positive finite number of hours')
    else:
        result['plan']['timeout_hours_per_stage'] = timeout_hours
    warnings.extend(['Preflight checks paths and JSON metadata only; it does not rehash data or prove readiness for training.',
                     'BART is included: historical fitting took about 7069 seconds plus 175 seconds prediction. The full job may exceed two hours and a four-hour stage timeout can still stop it.',
                     '20 GiB free disk is a minimum, not a guarantee the full job fits; the future guard must stop on threshold violations.',
                     'Each invocation requires a separate private database; no ambient tracking server will be reused.'])
    if 'MLFLOW_RUN_ID' in os.environ:
        errors.append('MLFLOW_RUN_ID is present; an ambient run cannot be reused')
    required = {'dataset': root.parent / 'creditcard.csv', 'indices': root / 'artifacts/splits/academic_indices.csv',
                'split_manifest': root / 'artifacts/splits/academic_manifest.json',
                'preparation_manifest': root / 'artifacts/preparation/preparation_manifest.json',
                'training_config': root / 'configs/training.json',
                'adjustment_config': root / 'rf_xgb_adjustments/configurations.json',
                'registry': root / 'stage3_comparison/registry.py', 'requirements': root / 'requirements.txt',
                'training_engine': root / 'scripts/train_comparison.py',
                'adjustment_engine': root / 'rf_xgb_adjustments/production.py',
                'stage3_engine': root / 'stage3_comparison/production.py'}
    for name, path in required.items():
        paths[name] = str(path)
        if not path.is_file():
            errors.append(f'Missing required file: {path}')
    paths['private_database_preview'] = str(root / 'artifacts/full_pipeline/<invocation-id>/stage001/mlflow/mlflow.db')
    documents = {}
    for name in ('split_manifest', 'preparation_manifest', 'training_config', 'adjustment_config'):
        try:
            with required[name].open(encoding='utf-8') as stream:
                documents[name] = json.load(stream)
            if not isinstance(documents[name], dict):
                raise ValueError('expected JSON object')
        except (OSError, ValueError) as error:
            errors.append(f'Invalid {name}: {error}')
    for name, expected in (('training_config', 9), ('adjustment_config', 6)):
        if name in documents and len(documents[name]) != expected:
            errors.append(f'{name} must contain {expected} configurations')
    if 'split_manifest' in documents and documents['split_manifest'].get('fold_count') != 5:
        errors.append('Split manifest must declare five folds')
    if 'preparation_manifest' in documents and (not isinstance(documents['preparation_manifest'].get('features'), list) or len(documents['preparation_manifest']['features']) != 30):
        errors.append('Preparation manifest must declare 30 features')
    if required['registry'].is_file() and 'training_config' in documents and 'adjustment_config' in documents:
        try:
            registry = runpy.run_path(str(required['registry']))
            if len(registry['resolve_configurations'](root)) != 7:
                raise ValueError('expected seven fixed configurations')
        except (OSError, ValueError, KeyError, TypeError, SyntaxError) as error:
            errors.append(f'Invalid Stage 003 registry: {error}')
    for name in ('mlflow', 'scikit-learn', 'xgboost', 'stochtree', 'numpy', 'pandas', 'scipy', 'joblib', 'threadpoolctl', 'psutil'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
            errors.append(f'Missing installed package: {name}')
    try:
        import psutil
        resources['available_memory_bytes'] = psutil.virtual_memory().available
        if resources['available_memory_bytes'] < 3 * 1024 ** 3:
            errors.append('Available memory is below 3 GiB')
    except (ImportError, OSError, AttributeError) as error:
        errors.append(f'Cannot query available memory: {error}')
    try:
        resources['free_disk_bytes'] = shutil.disk_usage(root).free
        if resources['free_disk_bytes'] < 20 * 1024 ** 3:
            errors.append('Free disk is below 20 GiB')
    except OSError as error:
        errors.append(f'Cannot query free disk: {error}')
    resources['future_owned_tree_rss_limit_bytes'] = 10 * 1024 ** 3
    result['ready'] = not errors
    return result
