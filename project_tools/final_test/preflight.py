"""Read-only readiness checks; this does not authorize a holdout evaluation."""
import importlib.metadata
import json
import shutil
import sys
from pathlib import Path

from project_tools.final_test.protocol import notebook_digest, protocol_digest, resolve_protocol
from project_tools.final_test.receipt import ReceiptStore

FIXED_MODELS = [('primary', 'xgb_300_lr005_depth4_001'), ('secondary', 'rf_depth20_003'), ('secondary', 'knn_k3_003')]
FIXED_PARAMETERS = ({'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4, 'random_state': 42},
                    {'n_estimators': 100, 'max_depth': 20, 'random_state': 42},
                    {'n_neighbors': 3, 'weights': 'uniform', 'p': 2})
EXPECTED_COUNTS = {'development': {'rows': 227845, 'frauds': 393}, 'test': {'rows': 56962, 'frauds': 99}}
REQUIRED_FILES = ('configs/training.json', 'rf_xgb_adjustments/configurations.json',
                  'artifacts/preparation/preparation_manifest.json', 'artifacts/splits/academic_manifest.json',
                  'artifacts/splits/academic_indices.csv')
PACKAGES = ('mlflow', 'scikit-learn', 'xgboost', 'pandas', 'numpy', 'joblib', 'threadpoolctl',
            'nbclient', 'jupyter_client', 'nbformat', 'ipykernel', 'psutil')


def _versions():
    versions, errors = {'python': sys.version.split()[0]}, []
    for package in PACKAGES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
            errors.append(f'Missing dependency: {package}')
    return versions, errors


def _resources(root):
    try:
        import psutil
        values = {'available_memory_bytes': psutil.virtual_memory().available,
                  'free_disk_bytes': shutil.disk_usage(root).free}
        errors = []
        if values['available_memory_bytes'] < 3 * 2**30:
            errors.append('Available memory is below 3 GiB')
        if values['free_disk_bytes'] < 20 * 2**30:
            errors.append('Free disk space is below 20 GiB')
        return values, errors
    except (ImportError, OSError) as exc:
        return {}, [f'Cannot inspect resources: {exc}']


def _interpreter_error(root):
    expected = root.parent.parent / 'Parcial' / '.venv' / 'Scripts' / 'python.exe'
    if expected.is_file() and Path(sys.executable).resolve() != expected.resolve():
        return f'Expected interpreter: {expected}'
    return None


def collect_preflight(root):
    root = Path(root)
    result = {'ready': False, 'errors': [], 'receipt_state': 'unknown', 'mode': None,
              'protocol_hash': None, 'notebook_hash': None, 'models': [], 'counts': None,
              'resources': {}, 'versions': {}}
    errors = result['errors']
    for path in [root.parent / 'creditcard.csv', *(root / name for name in REQUIRED_FILES)]:
        if not path.is_file():
            errors.append(f'Missing required file: {path}')
    result['versions'], version_errors = _versions()
    result['resources'], resource_errors = _resources(root)
    errors.extend(version_errors + resource_errors)
    interpreter_error = _interpreter_error(root)
    if interpreter_error:
        errors.append(interpreter_error)
    try:
        notebook = json.loads((root / '06_evaluacion_final_test.ipynb').read_text(encoding='utf-8'))
        cells = notebook['cells']
        if not any(c.get('cell_type') == 'code' and c.get('source') for c in cells) or not any(
                'predeclared_protocol' in c.get('metadata', {}).get('tags', []) and c.get('source') for c in cells):
            raise ValueError('Notebook needs code and a predeclared protocol')
        result['notebook_hash'] = notebook_digest(notebook)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f'Invalid notebook: {exc}')
    protocol = None
    try:
        protocol = resolve_protocol(root)
        models = protocol['models']
        if [(m['role'], m['config_id']) for m in models] != FIXED_MODELS or protocol['data']['counts'] != EXPECTED_COUNTS:
            raise ValueError('Fixed roles, configurations or counts changed')
        if any(any(m['params'].get(k) != v for k, v in rules.items()) for m, rules in zip(models, FIXED_PARAMETERS)):
            raise ValueError('Fixed model parameters changed')
        ReceiptStore._identity(protocol)
        result.update(protocol_hash=protocol_digest(protocol), models=models, counts=protocol['data']['counts'])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        protocol = None
        errors.append(f'Invalid protocol: {exc}')
    try:
        store = ReceiptStore(root)
        receipt = store.read()
        if receipt is None:
            result.update(receipt_state='missing', mode='fresh')
        else:
            result['receipt_state'] = receipt.get('status', 'malformed')
            if protocol is None or receipt.get('status') != 'completed':
                raise ValueError('Incomplete or incompatible receipt; human review required')
            store.load_completed(protocol)
            result['mode'] = 'cached_results'
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f'Receipt: {exc}; human review required')
    result['ready'] = not errors
    return result
