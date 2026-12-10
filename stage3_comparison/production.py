"""Stage 3 baseline capture and audited batch orchestration."""

import base64
from contextlib import closing
import hashlib
import json
import math
import os
import sqlite3
import uuid
from pathlib import Path


_RUN_REFERENCE_COLUMNS = frozenset(('run_uuid', 'run_id', 'source_run_id',
                                    'source_id', 'destination_id'))


def _quote(identifier):
    return '"' + identifier.replace('"', '""') + '"'


def _encode(value):
    if isinstance(value, bytes):
        return {'sqlite_blob_base64': base64.b64encode(value).decode('ascii')}
    return value


def _snapshot(connection, run_ids):
    """Capture rows directly referencing baseline run IDs in one read transaction."""
    tables = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    ).fetchall()
    selected = {}
    for (name,) in tables:
        columns = [row[1] for row in connection.execute(f'PRAGMA table_info({_quote(name)})')]
        references = [column for column in columns if column in _RUN_REFERENCE_COLUMNS]
        if not references:
            continue
        positions = [columns.index(column) for column in references]
        wanted = set(run_ids)
        rows = connection.execute(f'SELECT * FROM {_quote(name)}')
        # Preserve duplicate rows: they can be meaningful metric history.
        encoded = sorted(json.dumps([_encode(value) for value in row], sort_keys=True,
                                    separators=(',', ':'), allow_nan=False)
                         for row in rows if any(row[position] in wanted for position in positions))
        selected[name] = {'columns': columns, 'rows': encoded}
    return selected


def _read_snapshot(database, old_ids=None):
    uri = Path(database).resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute('BEGIN')
        if old_ids is None:
            old_ids = [row[0] for row in connection.execute('SELECT run_uuid FROM runs ORDER BY run_uuid')]
        return {'run_ids': sorted(old_ids), 'tables': _snapshot(connection, old_ids)}


def capture_run_snapshot(database):
    """Capture existing run-linked rows without constructing a tracking client."""
    return _read_snapshot(database)


def verify_run_snapshot(database, baseline):
    """Reject changes to old run-linked rows while allowing unrelated new runs."""
    if _read_snapshot(database, baseline['run_ids']) != baseline:
        raise ValueError('Historical run-linked rows changed')


def _hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if hasattr(value, 'item'):
        return _json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_json_value(value), indent=2, allow_nan=False), encoding='utf-8')


def _historical_inventory(root):
    """Record old non-MLflow artifact metadata, not expensive content hashes."""
    artifacts = root / 'artifacts'
    entries = {}
    if artifacts.exists():
        for path in sorted(artifacts.rglob('*')):
            if not path.is_file():
                continue
            relative = path.relative_to(artifacts)
            if relative.parts[0] == 'stage3_comparison':
                continue
            if relative.parts[:2] == ('training', 'mlflow') and relative.parts[2:3] != ('artifacts',):
                continue
            stat = path.stat()
            entries[str(relative)] = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    return entries


def publish_validated_batch(root, marker_path, before_publish=lambda: None):
    """Publish only the exact audited manifest named by this guard's marker."""
    root = Path(root).resolve()
    marker = json.loads(Path(marker_path).read_text(encoding='utf-8'))
    batch_id = marker['batch_id']
    if len(batch_id) != 32 or any(c not in '0123456789abcdef' for c in batch_id):
        raise ValueError('Invalid batch identity')
    output = root / 'artifacts/stage3_comparison'
    path = output / 'batches' / batch_id / 'manifest.json'
    if _hash_file(path) != marker['manifest_sha256']:
        raise ValueError('Audited manifest identity changed')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest['batch_id'] != batch_id:
        raise ValueError('Batch identity mismatch')
    if any(_hash_file(path) != digest for path, digest in manifest['source_sha256'].items()):
        raise ValueError('Source files changed after audit')
    batch = path.parent
    if any(_hash_file(batch / name) != digest for name, digest in manifest['artifact_sha256'].items()):
        raise ValueError('Audited artifacts changed')
    before_publish()
    candidate = output / f'.candidate_{batch_id}.json'
    try:
        _write_json(candidate, manifest)
        before_publish()
        os.replace(candidate, output / 'latest_comparison.json')
    finally:
        if candidate.exists():
            candidate.unlink()


def run_stage3(root=None, *, validator=None, expected_baseline=260, publish=False):
    """Fit the fixed seven configurations and publish only after saved-results validation.

    ``validator(root, batch_id)`` must raise on invalid saved evidence. The default
    auditor is imported before any output or tracker mutation.
    """
    if validator is None:
        from stage3_comparison.audit import audit_saved_results
        validator = audit_saved_results
    from stage3_comparison.inputs import load_stage3_inputs
    from rf_xgb_adjustments.training import FEATURES
    from stage3_comparison.registry import DECLARATIONS, resolve_configurations
    from stage3_comparison.tracking import record_configuration

    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    bundle = load_stage3_inputs(root)
    configs = resolve_configurations(root)
    if set(configs) != set(DECLARATIONS):
        raise ValueError('Expected seven fixed configurations')
    database = root / 'artifacts/training/mlflow/mlflow.db'
    old_runs = capture_run_snapshot(database)
    if expected_baseline is not None and len(old_runs['run_ids']) != expected_baseline:
        raise ValueError('Unexpected historical run count')

    source_paths = [root / 'configs/training.json', root / 'rf_xgb_adjustments/configurations.json']
    for folder in ('stage3_comparison', 'scripts', 'rf_xgb_adjustments'):
        source_paths.extend((root / folder).glob('*.py'))
    for pattern in ('*.ipynb', 'configs/*.json', 'artifacts/splits/*.json',
                    'artifacts/splits/*.csv', 'artifacts/preparation/*.json',
                    'artifacts/training/latest*.json', 'artifacts/rf_xgb_adjustments/latest*.json'):
        source_paths.extend(root.glob(pattern))
    hashes = dict(bundle.get('source_snapshot', {}))
    hashes.update({str(path.resolve()): _hash_file(path) for path in source_paths if path.is_file()})
    baseline = {'run_snapshot': old_runs, 'source_sha256': hashes,
                'historical_artifact_inventory': _historical_inventory(root),
                'inventory_scope': 'artifacts excluding stage3_comparison and MLflow database/runtime files'}
    batch_id = uuid.uuid4().hex
    output = root / 'artifacts/stage3_comparison'
    batch = output / 'batches' / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    _write_json(batch / 'baseline.json', baseline)

    from scripts.mlflow_tracking import LocalTracking
    import pandas as pd

    tracker = LocalTracking(root / 'artifacts/training/mlflow', experiment_name='creditcardfraud')
    try:
        metadata = {'source_batch_id': bundle['source_batch_id'], 'provenance': bundle['provenance'],
                    'versions': bundle['versions'], 'reference_runs': bundle['reference_runs'],
                    'features': FEATURES, 'std_ddof': 0, 'test_fitted_transformed_or_predicted': False}
        rows, runs, results = [], {}, {}
        for name, config in configs.items():
            result = record_configuration(bundle['data'], bundle['indices'], name, config, batch, tracker, metadata)
            runs[name] = result['runs']
            models = [batch / name / f'fold_{fold}' / 'pipeline.pkl' for fold in range(5)]
            results[name] = {'summary': result['summary'], 'folds': result['evidence'],
                             'oof_path': f'{name}_oof.csv', 'folds_path': f'{name}_folds.csv',
                             'models': [{'path': str(path.relative_to(batch)), 'sha256': _hash_file(path)}
                                        for path in models]}
            rows.append({'config_id': name, 'algorithm': config['algorithm'], **result['summary']})
        pd.DataFrame(rows).to_csv(batch / 'comparison.csv', index=False)
        verify_run_snapshot(database, old_runs)
        current = capture_run_snapshot(database)
        all_new_ids = [item for run in runs.values() for item in [run['parent'], *run['children']]]
        if len(set(all_new_ids)) != 42 or set(current['run_ids']) - set(old_runs['run_ids']) != set(all_new_ids):
            raise ValueError('Expected exactly 42 new unique run IDs')
        if any(_hash_file(path) != digest for path, digest in hashes.items()):
            raise ValueError('Source files changed during training')
        manifest = {'batch_id': batch_id, 'batch_dir': str(batch), 'source_batch_id': bundle['source_batch_id'],
                    'configurations': configs, 'run_ids': runs, 'results': results,
                    'provenance': bundle['provenance'], 'versions': bundle['versions'],
                    'reference_runs': bundle['reference_runs'], 'source_sha256': hashes,
                    'tracking_uri': tracker.uri, 'experiment_id': tracker.experiment_id,
                    'baseline_path': 'baseline.json', 'comparison_path': 'comparison.csv',
                    **{key: bundle[key] for key in ('source_snapshot', 'current_source_identity',
                        'historical_provenance', 'historical_versions', 'provenance_differences',
                        'version_differences', 'fold_training_row_sha256')},
                    'artifact_sha256': {str(p.relative_to(batch)): _hash_file(p)
                                        for p in batch.rglob('*') if p.is_file()}}
        _write_json(batch / 'manifest.json', manifest)
        validator(root, batch_id)
        if publish:
            marker = batch / 'validated.json'
            _write_json(marker, {'batch_id': batch_id, 'manifest_sha256': _hash_file(batch / 'manifest.json')})
            publish_validated_batch(root, marker)
        return _json_value(manifest)
    finally:
        tracker.client._tracking_client.store.engine.dispose()
