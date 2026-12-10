"""Read-only validation of invocation-owned SQLite tracking records."""
from contextlib import closing
import math
from pathlib import Path
import re
import sqlite3
import statistics


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _table(db, table, run_id):
    rows = db.execute(f'SELECT key, value FROM {table} WHERE run_uuid=?', (run_id,)).fetchall()
    _require(len(rows) == len(dict(rows)), f'Duplicate {table} keys')
    return dict(rows)


def _close(actual, expected):
    try:
        actual, expected = float(actual), float(expected)
    except (TypeError, ValueError):
        raise ValueError('Invalid metric') from None
    _require(math.isfinite(actual) and math.isfinite(expected)
             and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), 'Metric mismatch')


def validate_tracking(paths, stage_result, metrics, previous_snapshot=None):
    """Check new runs and preserve earlier run-linked rows; never open a client."""
    from stage3_comparison.production import capture_run_snapshot, verify_run_snapshot

    stage = stage_result['stage']
    counts = {'001': 9, '002': 6, '003': 7}
    _require(stage in counts and stage_result['invocation_id'] == paths.invocation_id,
             'Invocation or stage mismatch')
    tracker = stage_result['tracking']
    paths.validate_tracker(tracker)
    paths.validate_batch(stage, stage_result['batch_id'], stage_result['batch_dir'])
    database = paths.stage_root('001') / 'mlflow' / 'mlflow.db'
    _require(database.resolve().parent == paths.stage_root('001') / 'mlflow'
             and database.is_file() and stage_result['tracking_uri'] == tracker.uri,
             'Private tracking database mismatch')
    manifest = stage_result['manifest']
    configs = manifest['configurations']
    runs = stage_result['run_ids']
    verified = metrics['configurations']
    _require(len(configs) == counts[stage] and set(configs) == set(runs) == set(verified)
             and manifest['run_ids'] == runs and manifest['batch_id'] == stage_result['batch_id']
             and manifest['tracking_uri'] == tracker.uri, 'Stage envelope mismatch')
    _require(previous_snapshot is not None or stage == '001', 'Previous snapshot required')
    old = set(previous_snapshot['run_ids']) if previous_snapshot is not None else set()
    if previous_snapshot is not None:
        verify_run_snapshot(database, previous_snapshot)
    ids = []
    for run in runs.values():
        _require(len(run['children']) == 5, 'Expected five child runs')
        ids.extend([run['parent'], *run['children']])
    _require(len(set(ids)) == counts[stage] * 6 and not old.intersection(ids)
             and all(isinstance(i, str) and re.fullmatch(r'[0-9a-f]{32}', i) for i in ids),
             'Invalid or overlapping run IDs')
    displays = stage_result.get('display_config_ids', {})
    if displays:
        _require(stage == '002' and set(displays) == set(configs) and
                 all(displays[n] == n.removesuffix('_001') + '_002' for n in configs),
                 'Invalid display aliases')
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        current = [row[0] for row in db.execute('SELECT run_uuid FROM runs')]
        _require(len(current) == len(set(current)) and set(current) == old | set(ids),
                 'Unexpected database run IDs')
        for name, config in configs.items():
            evidence = verified[name]
            _require(evidence['configuration'] == config, 'Configuration evidence mismatch')
            folds = evidence['folds']
            _require(len(folds) == 5 and {row['fold'] for row in folds} == set(range(5)),
                     'Fold evidence mismatch')
            fold_map = {row['fold']: row for row in folds}
            expected_tags = {'batch_id': stage_result['batch_id'], 'config_id': name,
                             'algorithm': config['algorithm'], 'stage': 'cv',
                             'logical_stage': stage, 'pipeline_invocation_id': paths.invocation_id}
            for fold, run_id in [(None, runs[name]['parent']), *enumerate(runs[name]['children'])]:
                row = db.execute('SELECT r.status, e.name FROM runs r JOIN experiments e '
                                 'ON r.experiment_id=e.experiment_id WHERE r.run_uuid=?', (run_id,)).fetchall()
                _require(row == [('FINISHED', 'creditcardfraud')], 'Run status or experiment mismatch')
                tags = _table(db, 'tags', run_id)
                if 'display_alias' in tags:
                    _require(displays and tags['display_alias'] == displays[name], 'Display alias mismatch')
                wanted = dict(expected_tags, role='cv_summary' if fold is None else 'cv_fold')
                if fold is not None:
                    wanted.update({'fold': str(fold), 'mlflow.parentRunId': runs[name]['parent']})
                else:
                    _require('fold' not in tags and 'mlflow.parentRunId' not in tags, 'Parent linkage mismatch')
                _require(all(tags.get(k) == str(v) for k, v in wanted.items()), 'Run tags mismatch')
                params = _table(db, 'params', run_id)
                for key, value in config['params'].items():
                    _require(params.get('classifier__' + key, params.get(key)) == str(value),
                             f'Parameter mismatch: {key}')
                actual = _table(db, 'latest_metrics', run_id)
                for metric in ('accuracy', 'precision', 'recall', 'f1'):
                    values = [float(fold_map[i][metric]) for i in range(5)]
                    if fold is None:
                        _close(actual.get(f'cv_{metric}_mean'), statistics.mean(values))
                        _close(actual.get(f'cv_{metric}_std'), statistics.pstdev(values))
                    else:
                        _close(actual.get(f'val_{metric}'), values[fold])
    snapshot = capture_run_snapshot(database)
    _require(set(snapshot['run_ids']) == old | set(ids), 'Tracking changed during audit')
    if previous_snapshot is not None:
        verify_run_snapshot(database, previous_snapshot)
    return {'run_snapshot': snapshot, 'run_count': len(ids), 'run_ids': ids}
