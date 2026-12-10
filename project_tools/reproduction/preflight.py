"""Read-only checks for a future full reproduction."""
from importlib.util import find_spec
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

EXPECTED_CSV_SHA256 = '76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89'
MODULES = ('numpy', 'pandas', 'sklearn', 'matplotlib', 'scipy', 'mlflow', 'xgboost',
           'stochtree', 'joblib', 'threadpoolctl', 'psutil')


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def collect_preflight(root, *, require_holdout=True):
    root = Path(root).resolve()
    errors = []
    receipt = root / 'artifacts/final_test/holdout_receipt.json'
    if require_holdout and (receipt.exists() or receipt.is_symlink()):
        errors.append('Global holdout receipt exists or is malformed; full reproduction is blocked')
    if sys.version_info[:2] != (3, 12):
        errors.append('Python 3.12 is required')
    if 'MLFLOW_RUN_ID' in os.environ:
        errors.append('Ambient MLFLOW_RUN_ID is not permitted')
    source = root.parent / 'creditcard.csv'
    try:
        if sha256(source) != EXPECTED_CSV_SHA256:
            errors.append('CSV checksum does not match the original dataset')
    except OSError as exc:
        errors.append(f'CSV unavailable: {exc}')
    try:
        from project_tools.reproduction.prepare import FILES, HELPERS, prerequisite_status
        if prerequisite_status(root) == 'existing':
            index, split_path, prep_path = (root / name for name in FILES)
            split = json.loads(split_path.read_text(encoding='utf-8'))
            prep = json.loads(prep_path.read_text(encoding='utf-8'))
            if (split['source_sha256'] != EXPECTED_CSV_SHA256 or split['index_sha256'] != sha256(index)
                    or prep['source_sha256'] != EXPECTED_CSV_SHA256
                    or prep['split_index_sha256'] != split['index_sha256']
                    or prep['split_manifest_sha256'] != sha256(split_path)
                    or prep['helper_sha256'] != {name: sha256(root / name) for name in HELPERS}):
                raise ValueError('Existing prerequisite fingerprints do not match')
    except (ValueError, OSError, KeyError, TypeError) as exc:
        errors.append(str(exc))
    for module in MODULES:
        try:
            available = find_spec(module) is not None
        except (ImportError, ValueError):
            available = False
        if not available:
            errors.append(f'Missing package: {module}')
    try:
        import psutil
        if psutil.virtual_memory().available < 3 * 1024 ** 3:
            errors.append('Available memory is below 3 GiB')
    except (ImportError, OSError, AttributeError) as exc:
        errors.append(f'Cannot check memory: {exc}')
    try:
        if shutil.disk_usage(root).free < 20 * 1024 ** 3:
            errors.append('Free disk is below 20 GiB')
    except OSError as exc:
        errors.append(f'Cannot check disk: {exc}')
    return {'ready': not errors, 'errors': errors, 'training_started': False}
