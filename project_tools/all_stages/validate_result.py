"""Independently recheck an invocation's saved evidence, without publishing it."""
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sqlite3
import time

import psutil

from .fingerprints import verify_sources
from .supervisor import GIB


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_result(context, *, clock=time.monotonic, resource_callback=None):
    """Return validated worker evidence; never publish or deserialize models."""
    guard = context['guard']
    events = guard.get('completed_events')
    _require(guard.get('reason') is None and guard.get('exit_code') == 0
             and guard.get('cleanup_errors') == [] and isinstance(events, list)
             and [event.get('stage') for event in events] == ['001', '002', '003'],
             'Guard is not eligible')
    finished = guard.get('supervision_finished_at')
    remaining = guard.get('stage_seconds_remaining')
    _require(all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                 for x in (finished, remaining)) and remaining > 0, 'Invalid guard deadline')
    deadline = finished + remaining
    paths = context['paths']

    def check():
        _require(clock() < deadline, 'Final validation exceeded stage deadline')
        if resource_callback is not None:
            resource_callback()
        else:
            _require(psutil.virtual_memory().available >= 3 * GIB, 'Available memory below 3 GiB')
            _require(shutil.disk_usage(paths.root).free >= 20 * GIB, 'Free disk below 20 GiB')
            _require(psutil.Process().memory_info().rss <= 10 * GIB, 'Process RSS exceeds 10 GiB')
        _require(clock() < deadline, 'Final validation exceeded stage deadline')

    def digest(path):
        result = hashlib.sha256()
        with path.open('rb') as stream:
            while True:
                check()
                block = stream.read(1024 * 1024)
                if not block:
                    break
                result.update(block)
        return result.hexdigest()

    def owned_file(batch, name):
        _require(isinstance(name, str) and name != '', 'Invalid artifact name')
        relative = Path(name)
        _require(not relative.is_absolute() and '..' not in relative.parts, 'Artifact escapes batch')
        path = (batch / relative).resolve()
        _require(path.is_relative_to(batch) and path.is_file(), 'Missing or escaped artifact')
        return path

    check()
    owner = json.loads((paths.root / 'owner.json').read_text(encoding='utf-8'))
    _require(owner.get('invocation_id') == paths.invocation_id and owner.get('nonce') == context['nonce']
             and owner.get('root') == str(paths.full_pipeline_root.parent.parent), 'Invalid invocation owner')
    marker_path = Path(context['result_path'])
    _require(marker_path.resolve() == paths.root / 'worker_result.json', 'Invalid result path')
    marker = json.loads(marker_path.read_text(encoding='utf-8'))
    _require(marker.get('status') == 'audited' and marker.get('invocation_id') == paths.invocation_id
             and isinstance(context['nonce'], str) and context['nonce']
             and marker.get('nonce') == context['nonce'], 'Invalid marker identity')
    database = paths.stage_root('001') / 'mlflow' / 'mlflow.db'
    _require(database.resolve() == database and marker.get('private_store_URI') == 'sqlite:///' + database.as_posix(),
             'Invalid private store')
    source = marker['source_snapshot']
    verify_sources(source)
    check()
    bindings = marker['stages']
    _require(isinstance(bindings, list) and len(bindings) == 3, 'Invalid proof bindings')
    all_rows, all_ids, batches, proofs = [], set(), set(), []
    for stage, size, event, binding in zip(('001', '002', '003'), (9, 6, 7), events, bindings):
        _require(binding.get('stage') == stage and event.get('event') == 'stage_completed'
                 and event.get('invocation_id') == paths.invocation_id
                 and all(event.get(key) == binding.get(key) for key in
                         ('stage', 'batch_id', 'proof_path', 'proof_sha256', 'manifest_sha256', 'row_count')),
                 'Event and proof binding mismatch')
        proof_path = Path(binding['proof_path'])
        batch = paths.validate_batch(stage, binding['batch_id'], proof_path.parent)
        _require(proof_path.resolve() == batch / 'proof.json' and binding['batch_id'] not in batches,
                 'Invalid proof path or repeated batch')
        batches.add(binding['batch_id'])
        _require(digest(proof_path) == binding['proof_sha256'], 'Proof hash mismatch')
        proof = json.loads(proof_path.read_text(encoding='utf-8'))
        manifest_path = owned_file(batch, 'manifest.json')
        _require(digest(manifest_path) == binding['manifest_sha256'], 'Manifest hash mismatch')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        _require(proof['stage'] == stage and proof['invocation_id'] == paths.invocation_id
                 and proof['batch_id'] == binding['batch_id'] == manifest['batch_id']
                 and proof['manifest_sha256'] == binding['manifest_sha256'], 'Proof identity mismatch')
        runs = manifest['run_ids']
        configs = set(runs)
        _require(len(configs) == size and set(manifest['configurations']) == configs
                 and set(proof['model_sha256']) == configs, 'Configuration mismatch')
        stage_ids = []
        for config, run in runs.items():
            _require(isinstance(config, str) and config and Path(config).name == config
                     and isinstance(run['children'], list) and len(run['children']) == 5,
                     'Invalid configuration runs')
            stage_ids.extend([run['parent'], *run['children']])
            hashes = proof['model_sha256'][config]
            _require(isinstance(hashes, list) and len(hashes) == 5, 'Invalid model hashes')
            for fold, expected in enumerate(hashes):
                _require(digest(owned_file(batch, f'{config}/fold_{fold}/pipeline.pkl')) == expected,
                         'Model hash mismatch')
        _require(all(isinstance(i, str) and re.fullmatch(r'[0-9a-f]{32}', i) for i in stage_ids)
                 and len(set(stage_ids)) == size * 6 and not all_ids.intersection(stage_ids)
                 and proof['run_count'] == size * 6 and len(proof['run_ids']) == size * 6
                 and set(proof['run_ids']) == set(stage_ids), 'Run binding mismatch')
        all_ids.update(stage_ids)
        snapshot_ids = proof['run_snapshot']['run_ids']
        _require(len(snapshot_ids) == len(all_ids) and set(snapshot_ids) == all_ids, 'Snapshot run mismatch')
        rows = proof['rows']
        _require(isinstance(rows, list) and len(rows) == size == binding['row_count']
                 and {r['CanonicalConfigID'] for r in rows} == configs
                 and proof['models_verified'] == size * 5, 'Proof rows or model count mismatch')
        for row in rows:
            _require(row['Stage'] == stage and row['BatchID'] == binding['batch_id']
                     and all(isinstance(row[k], str) and row[k] for k in ('Algorithm', 'CanonicalConfigID', 'DisplayConfigID'))
                     and all(isinstance(row[k], (int, float)) and not isinstance(row[k], bool)
                             and math.isfinite(row[k]) and 0 <= row[k] <= 1
                             for k in ('Recall', 'Precision', 'F1', 'Accuracy')), 'Invalid result row')
        for name, expected in manifest.get('artifact_sha256', {}).items():
            _require(digest(owned_file(batch, name)) == expected, 'Artifact hash mismatch')
        all_rows.extend(rows)
        proofs.append(proof)
    _require(json.dumps(marker['rows'], sort_keys=True, allow_nan=False) ==
             json.dumps(all_rows, sort_keys=True, allow_nan=False) and marker['models_verified'] == 110
             and marker['unique_run_ids'] == 132, 'Marker totals mismatch')
    coverage = {'sampled_predictions': proofs[0]['bart_sampled_predictions'],
                'limit_per_class_per_fold': proofs[0]['bart_sampling_limit_per_class_per_fold'],
                'convergence_verified': proofs[0]['bart_convergence_verified']}
    _require(all(type(p['total_validation_predictions_replayed']) is int and
                 p['total_validation_predictions_replayed'] >= 0 and
                 type(p['bart_sampled_predictions']) is int and p['bart_sampled_predictions'] >= 0
                 for p in proofs) and marker['bart_sample_coverage'] == coverage
             and coverage['limit_per_class_per_fold'] == 64
             and coverage['convergence_verified'] is False, 'BART coverage mismatch')
    check()
    with closing(sqlite3.connect(database.as_uri() + '?mode=ro', uri=True)) as connection:
        records = connection.execute('SELECT run_uuid, status FROM runs').fetchall()
    _require(len(records) == 132 and {row[0] for row in records} == all_ids
             and all(row[1] == 'FINISHED' for row in records), 'Private database runs mismatch')
    from stage3_comparison.production import verify_run_snapshot
    verify_run_snapshot(database, proofs[-1]['run_snapshot'])
    check()
    verify_sources(source)
    check()
    return {'rows': all_rows, 'private_store_URI': marker['private_store_URI'], 'unique_run_ids': 132,
            'models_verified': 110, 'stages': bindings, 'source_snapshot': source,
            'bart_sample_coverage': coverage,
            'proof_coverage': [{'stage': p['stage'], 'run_count': p['run_count'],
                                'models_verified': p['models_verified'],
                                'total_validation_predictions_replayed': p['total_validation_predictions_replayed'],
                                'bart_sampled_predictions': p['bart_sampled_predictions']} for p in proofs],
            'total_validation_predictions_replayed': sum(p['total_validation_predictions_replayed'] for p in proofs)}
