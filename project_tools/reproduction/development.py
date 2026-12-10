"""Synchronous development-stage execution with owned, resumable evidence.

The caller must hold the run lock and arrange process isolation and interruption
handling. A started but incomplete stage is deliberately not retried.
"""
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from project_tools.all_stages import stages
from project_tools.all_stages.audit_records import audit_stage_records
from project_tools.all_stages.contracts import InvocationPaths
from project_tools.all_stages.fingerprints import capture_sources, fingerprint_files, verify_sources
from project_tools.all_stages.worker import _write_proof
from project_tools.reproduction import state
from project_tools.reproduction.preflight import sha256
from project_tools.reproduce import source_snapshot


def _ids(result):
    ids = [item for run in result['run_ids'].values() for item in [run['parent'], *run['children']]]
    if (any(len(run['children']) != 5 for run in result['run_ids'].values())
            or len(ids) != len(set(ids))
            or any(not isinstance(item, str) or not re.fullmatch(r'[0-9a-f]{32}', item) for item in ids)):
        raise ValueError('Invalid or duplicate run IDs')
    return set(ids)


def _files(batch):
    files = list(batch.rglob('*'))
    if any(path.is_symlink() for path in files):
        raise ValueError('Symlinks in stage evidence are not allowed')
    return fingerprint_files(path for path in files if path.is_file())


def _check_models(batch, runs, proof):
    hashes = proof['model_sha256']
    if set(hashes) != set(runs):
        raise ValueError('Model proof configuration mismatch')
    for name, expected in hashes.items():
        if not isinstance(name, str) or len(expected) != 5:
            raise ValueError('Invalid model proof')
        for fold, digest in enumerate(expected):
            path = (batch / name / f'fold_{fold}' / 'pipeline.pkl').resolve()
            if not path.is_relative_to(batch) or sha256(path) != digest:
                raise ValueError('Model proof hash mismatch')


def _tracker(paths, manifest):
    database = paths.stage_root('001') / 'mlflow' / 'mlflow.db'
    if not database.is_file() or database.is_symlink():
        raise ValueError('Private tracking database missing')
    from scripts.mlflow_tracking import LocalTracking
    tracker = LocalTracking(database.parent, experiment_name='creditcardfraud')
    paths.validate_tracker(tracker)
    if (tracker.uri != manifest['tracking_uri'] or
            str(tracker.experiment_id) != str(manifest['experiment_id'])):
        raise ValueError('Tracking experiment mismatch')
    return tracker


def _restore(paths, entry, context, tracker):
    stage = entry['stage']
    batch = paths.validate_batch(stage, entry['batch_id'],
                                 paths.stage_root(stage) / 'batches' / entry['batch_id'])
    if _files(batch) != entry['files']:
        raise ValueError('Stage evidence changed')
    manifest = json.loads((batch / 'manifest.json').read_text(encoding='utf-8'))
    proof = json.loads((batch / 'proof.json').read_text(encoding='utf-8'))
    if (sha256(batch / 'proof.json') != entry['proof_sha256'] or
            sha256(batch / 'manifest.json') != proof['manifest_sha256'] or
            proof['stage'] != stage or proof['batch_id'] != entry['batch_id'] or
            proof['invocation_id'] != paths.invocation_id):
        raise ValueError('Proof binding mismatch')
    result = {'stage': stage, 'invocation_id': paths.invocation_id, 'batch_id': entry['batch_id'],
              'batch_dir': batch, 'manifest_path': batch / 'manifest.json',
              'comparison_path': batch / 'comparison.csv', 'manifest': manifest,
              'run_ids': manifest['run_ids'], 'tracking_uri': tracker.uri, 'tracking': tracker,
              'context': context, 'audit_status': 'saved_pending_audit'}
    if stage == '002':
        result['display_config_ids'] = {name: name.removesuffix('_001') + '_002' for name in result['run_ids']}
    ids = _ids(result)
    if (len(ids) != {'001': 54, '002': 36, '003': 42}[stage] or
            set(proof['run_ids']) != ids or len(proof['rows']) != len(result['run_ids']) or
            proof['models_verified'] != len(result['run_ids']) * 5 or
            manifest['batch_id'] != entry['batch_id'] or
            Path(manifest['batch_dir']).resolve() != batch or manifest['tracking_uri'] != tracker.uri):
        raise ValueError('Proof run binding mismatch')
    _check_models(batch, result['run_ids'], proof)
    return result, proof


def _validate_existing(root, paths, entries, context):
    first = entries[0]
    first_batch = paths.validate_batch('001', first['batch_id'],
                                       paths.stage_root('001') / 'batches' / first['batch_id'])
    if _files(first_batch) != first['files']:
        raise ValueError('Original evidence changed')
    tracker = _tracker(paths, json.loads((first_batch / 'manifest.json').read_text(encoding='utf-8')))
    results, proofs, seen = [], [], set()
    for entry in entries:
        result, proof = _restore(paths, entry, context, tracker)
        ids = _ids(result)
        if seen & ids or set(proof['run_snapshot']['run_ids']) != seen | ids:
            raise ValueError('Cumulative proof binding mismatch')
        seen |= ids
        results.append(result)
        proofs.append(proof)
    from stage3_comparison.production import verify_run_snapshot
    database = paths.stage_root('001') / 'mlflow' / 'mlflow.db'
    verify_run_snapshot(database, proofs[-1]['run_snapshot'])
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        current = [row[0] for row in db.execute('SELECT run_uuid FROM runs')]
    if len(current) != len(set(current)) or set(current) != seen:
        raise ValueError('Unexpected database run IDs')
    # Audit only the latest stage: its previous snapshot already binds all
    # earlier rows, while its exact-set check rejects foreign or missing runs.
    previous = proofs[-2]['run_snapshot'] if len(proofs) > 1 else None
    audited = audit_stage_records(root, paths, results[-1], previous_snapshot=previous)
    if audited != proofs[-1]:
        raise ValueError('Latest audit differs from saved proof')
    return results, proofs, tracker, seen


def run_development(root, run_state, stage, emit):
    """Execute 04 or 05, or reuse its independently validated owned evidence."""
    if stage not in ('04', '05'):
        raise ValueError('Invalid development stage')
    root = Path(root).resolve()
    record = state.load_run(root, run_state['run_id'])
    if record != run_state or record['phase'] != 'prepared':
        raise ValueError('Stale or unprepared run state')
    development = record.get('development', {})
    entries = development.get('stages', [])
    expected = [entry.get('stage') for entry in entries]
    if development.get('status', 'complete') != 'complete' or expected not in ([], ['001'], ['001', '002', '003']):
        raise ValueError('Partial or invalid development state')
    if stage == '05' and not entries:
        raise ValueError('Stage 04 must complete first')
    if source_snapshot(root) != record['sources'] or any(
            sha256(root / name) != digest for name, digest in record['prerequisites'].items()):
        raise ValueError('Prepared sources or prerequisites changed')
    paths = InvocationPaths(root / 'artifacts/full_pipeline', record['invocation_id'])
    snapshot = capture_sources(root)
    if entries and development['source_snapshot'] != snapshot:
        raise ValueError('Development source snapshot changed')
    context = stages.load_current_inputs(root)
    context['invocation_source_sha256'] = snapshot
    verify_sources(snapshot)
    results, proofs, tracker, seen = ([], [], None, set())
    if entries:
        results, proofs, tracker, seen = _validate_existing(root, paths, entries, context)
    if (stage == '04' and entries) or (stage == '05' and len(entries) == 3):
        cumulative = [row for proof in proofs for row in proof['rows']]
        rows = proofs[0]['rows'] if stage == '04' else cumulative[9:]
        return {'stage': stage, 'status': 'reused', 'rows': rows, 'cumulative_rows': cumulative,
                'stages': entries}
    pending = ('001',) if stage == '04' else ('002', '003')
    record['development'] = {'status': 'running', 'stages': entries, 'source_snapshot': snapshot}
    state._write(state._directory(root, record['run_id']) / 'state.json', record)
    for current in pending:
        emit({'event': 'stage_started', 'stage': current, 'invocation_id': paths.invocation_id})
        verify_sources(snapshot)
        callback = lambda event: emit({**event, 'stage': current, 'invocation_id': paths.invocation_id})
        if current == '001':
            result = stages.run_stage001(root, paths, context, progress_callback=callback)
            tracker = result['tracking']
        elif current == '002':
            result = stages.run_stage002(root, paths, results[0], progress_callback=callback)
        else:
            result = stages.run_stage003(root, paths, results[0], results[1], progress_callback=callback)
        if (result['stage'] != current or result['invocation_id'] != paths.invocation_id or
                result['context'] is not context or result['tracking'] is not tracker or
                result['tracking_uri'] != tracker.uri):
            raise ValueError('Stage binding mismatch')
        paths.validate_tracker(tracker)
        batch = paths.validate_batch(current, result['batch_id'], result['batch_dir'])
        ids = _ids(result)
        if len(ids) != {'001': 54, '002': 36, '003': 42}[current] or ids & seen:
            raise ValueError('Invalid stage run count or overlapping IDs')
        displays = result.get('display_config_ids', {})
        if current == '002' and displays != {name: name.removesuffix('_001') + '_002' for name in result['run_ids']}:
            raise ValueError('Invalid display aliases')
        for name, run in result['run_ids'].items():
            for run_id in [run['parent'], *run['children']]:
                tracker.client.set_tag(run_id, 'logical_stage', current)
                tracker.client.set_tag(run_id, 'pipeline_invocation_id', paths.invocation_id)
                if current == '002':
                    tracker.client.set_tag(run_id, 'display_alias', displays[name])
        previous = proofs[-1]['run_snapshot'] if proofs else None
        proof = audit_stage_records(root, paths, result, previous_snapshot=previous)
        verify_sources(snapshot)
        if (proof['stage'] != current or proof['invocation_id'] != paths.invocation_id or
                proof['batch_id'] != result['batch_id'] or set(proof['run_ids']) != ids or
                len(proof['rows']) != len(result['run_ids']) or proof['models_verified'] != len(result['run_ids']) * 5 or
                set(proof['run_snapshot']['run_ids']) != seen | ids):
            raise ValueError('Stage proof binding mismatch')
        _check_models(batch, result['run_ids'], proof)
        proof_sha = _write_proof(batch / 'proof.json', proof)
        entry = {'stage': current, 'batch_id': result['batch_id'], 'proof_sha256': proof_sha, 'files': _files(batch)}
        entries.append(entry)
        results.append(result)
        proofs.append(proof)
        seen |= ids
        emit({'event': 'stage_completed', 'stage': current, 'invocation_id': paths.invocation_id})
    verify_sources(snapshot)
    if source_snapshot(root) != record['sources'] or any(
            sha256(root / name) != digest for name, digest in record['prerequisites'].items()):
        raise ValueError('Prepared sources or prerequisites changed during development')
    record['development']['status'] = 'complete'
    state._write(state._directory(root, record['run_id']) / 'state.json', record)
    cumulative = [row for proof in proofs for row in proof['rows']]
    return {'stage': stage, 'status': 'audited', 'rows': cumulative if stage == '04' else cumulative[9:],
            'cumulative_rows': cumulative, 'stages': entries}
