"""Run a fresh, invocation-owned reproduction or one explicitly named stage."""
import argparse
import csv
import json
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import uuid

from project_tools.reproduction.preflight import collect_preflight, sha256


def source_snapshot(root):
    root = Path(root).resolve()
    files = [root / 'requirements.txt', root / 'configs/training.json',
             root / 'rf_xgb_adjustments/configurations.json', root / 'project_tools/reproduce.py']
    for name in ('scripts', 'rf_xgb_adjustments', 'stage3_comparison',
                 'project_tools/all_stages', 'project_tools/final_test', 'project_tools/reproduction'):
        files.extend((root / name).rglob('*.py'))
    return {str(path.relative_to(root)): sha256(path) for path in sorted(set(files))}


def _guarded(root, run_id, stage, record):
    """Supervise only the owned worker tree, forwarding configuration events."""
    from project_tools.final_test import guard
    from project_tools.reproduction import state
    directory = state._directory(root, run_id)
    token = (directory / 'lock').read_text(encoding='utf-8')
    if not re.fullmatch(r'[0-9a-f]{32}', token):
        raise ValueError('Invalid run lock')
    command = [sys.executable, '-m', 'project_tools.reproduction.worker', str(root), run_id, stage,
               state._digest(record['sources']), token, str(os.getpid())]
    started, owned, messages = time.monotonic(), {}, queue.Queue()
    child = None
    reader = None
    completed = False
    evidence = {'stage': stage, 'peak_rss_bytes': 0, 'cleanup_errors': []}

    def resources():
        memory, disk = guard._resources(root)
        if memory < 3 * guard.GIB or disk < 20 * guard.GIB:
            raise RuntimeError('Insufficient memory or free disk')

    try:
        resources()
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONUTF8='1', PYTHONIOENCODING='utf-8')
        child = subprocess.Popen(command, cwd=root, env=environment, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', shell=False)
        def read_output():
            try:
                for line in child.stdout:
                    messages.put(line)
            finally:
                messages.put(None)
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        finished_output = False
        while True:
            resources()
            if time.monotonic() - started >= 4 * 3600:
                raise RuntimeError('Stage timeout exceeded')
            if child.poll() is None:
                try:
                    rss, owned = guard._sample(child, owned)
                    evidence['peak_rss_bytes'] = max(evidence['peak_rss_bytes'], rss)
                    if rss > 10 * guard.GIB:
                        raise RuntimeError('Owned process tree RSS exceeds 10 GiB')
                except guard.psutil.NoSuchProcess:
                    if child.poll() is None:
                        raise RuntimeError('Cannot sample worker')
            try:
                line = messages.get(timeout=.5)
                if line is None:
                    finished_output = True
                elif line.startswith('REPRO_EVENT '):
                    event = json.loads(line[len('REPRO_EVENT '):])
                    if not isinstance(event, dict):
                        raise ValueError('Invalid worker event')
                    if event.get('event') == 'worker_completed':
                        if (completed or event.get('stage') != stage or
                                event.get('invocation_id') != record['invocation_id']):
                            raise ValueError('Invalid worker completion binding')
                        completed = True
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                else:
                    print(line, end='', flush=True)
            except queue.Empty:
                pass
            if child.poll() is not None and finished_output and messages.empty():
                break
        if child.returncode != 0 or not completed:
            raise RuntimeError(f'Worker failed with exit code {child.returncode}')
        result_path = directory / f'worker_{stage}_{token}.json'
        if result_path.is_symlink():
            raise ValueError('Invalid worker result path')
        result = json.loads(result_path.read_text(encoding='utf-8'))
        if (result.get('run_id') != run_id or result.get('stage') != stage or
                result.get('invocation_id') != record['invocation_id'] or
                result.get('source_digest') != state._digest(record['sources']) or
                result.get('status') not in ('audited', 'evaluated', 'reused', 'verified') or
                (stage == 'audit06' and result.get('status') != 'verified')):
            raise ValueError('Worker result binding mismatch')
        evidence.update(exit_code=0, duration_seconds=time.monotonic() - started, worker_result=result)
        return evidence
    except BaseException as error:
        if child is not None:
            guard._stop(child, owned, evidence['cleanup_errors'])
            if evidence['cleanup_errors']:
                error.add_note('Worker cleanup errors: ' + '; '.join(evidence['cleanup_errors']))
        raise
    finally:
        if reader is not None:
            reader.join(timeout=2)
        if child is not None and child.stdout is not None:
            child.stdout.close()


def _write_table(path, rows):
    import io
    if not rows:
        raise ValueError('Missing table rows')
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                      for k, v in row.items()} for row in rows)
    text = out.getvalue()
    if path.exists():
        with path.open(encoding='utf-8', newline='') as stream:
            existing = stream.read()
        if existing != text:
            raise ValueError('Existing table differs from verified results')
    else:
        with path.open('x', encoding='utf-8', newline='') as stream:
            stream.write(text)
    print(text, end='', flush=True)
    print(f'CSV: {path}', flush=True)


def _fail_owned_receipt(root, record):
    from project_tools.final_test.receipt import ReceiptStore
    from project_tools.reproduction import state
    final = record.get('development', {}).get('final', {})
    store = ReceiptStore(root)
    receipt = store.read()
    if (receipt and receipt.get('evaluation_id') == final.get('evaluation_id') and
            receipt.get('owner_nonce') == final.get('owner_nonce') and
            receipt.get('status') in ('claimed', 'fitted', 'consumed', 'evaluated')):
        selection = json.loads((state._directory(root, record['run_id']) / 'selection.json').read_text(encoding='utf-8'))
        store.fail(selection['protocol'], final['evaluation_id'], final['owner_nonce'])


def run_pipeline(root, run_id, *, stages):
    from project_tools.reproduction import state
    from project_tools.reproduction.prepare import prepare, prerequisite_status
    from project_tools.final_test import guard
    from project_tools.final_test.api import _write_atomic
    from project_tools.final_test.receipt import ReceiptStore
    root = Path(root).resolve()
    started = time.monotonic()
    record = None
    try:
        ready = collect_preflight(root, require_holdout=(len(stages) > 1))
        if not ready['ready']:
            raise ValueError('; '.join(ready['errors']))
        directory = state._directory(root, run_id)
        created = False
        if 'prepare' in stages:
            prerequisite_status(root)
            if not directory.exists():
                state.create_run(root, run_id, source_snapshot(root))
                created = True
        if not directory.is_dir():
            raise ValueError('Run does not exist; execute preparation first')
        print(f'Run ID: {run_id}', flush=True)
        with state.run_lock(root, run_id):
            for stage in stages:
                record = state.load_run(root, run_id)
                if source_snapshot(root) != record['sources']:
                    raise ValueError('Source snapshot changed')
                if stage == 'prepare':
                    if record['phase'] == 'preparing' and not created:
                        raise ValueError('Incomplete run; automatic retry refused')
                    prepared = prepare(root)
                    if source_snapshot(root) != record['sources']:
                        raise ValueError('Source snapshot changed during preparation')
                    if record['phase'] == 'preparing':
                        state.complete_run(root, run_id, prepared['hashes'])
                    elif record['prerequisites'] != prepared['hashes']:
                        raise ValueError('Prepared prerequisites changed')
                    print(f'Preparation verified: {run_id}', flush=True)
                    continue
                if len(stages) > 1 and ReceiptStore(root).read() is not None:
                    raise ValueError('Global holdout receipt appeared during full reproduction')
                stage_started = time.monotonic()
                evidence = _guarded(root, run_id, stage, record)
                record = state.load_run(root, run_id)
                if stage in ('04', '05'):
                    dev = record.get('development', {})
                    completed_stages = [item.get('stage') for item in dev.get('stages', [])]
                    if (dev.get('status') != 'complete' or
                            (stage == '04' and completed_stages not in (['001'], ['001', '002', '003'])) or
                            (stage == '05' and completed_stages != ['001', '002', '003'])):
                        raise ValueError('Worker did not complete the requested stage')
                    from project_tools.reproduction.development import run_development
                    result = run_development(root, record, stage, lambda event: None)
                    print(f'\nDevelopment CV {stage}:', flush=True)
                    rows = result['cumulative_rows'] if stage == '05' else result['rows']
                    _write_table(directory / ('cv_cumulative.csv' if len(rows) == 22 else f'cv_{stage}.csv'), rows)
                elif stage == '06':
                    final = record['development']['final']
                    audit_guard = _guarded(root, run_id, 'audit06', record)
                    audit = audit_guard['worker_result']['audit']
                    if (state.load_run(root, run_id) != record or source_snapshot(root) != record['sources'] or
                            audit.get('status') != 'verified' or audit.get('evaluation_id') != final['evaluation_id'] or
                            audit.get('protocol_sha256') != final['protocol_sha256'] or
                            audit.get('selection_sha256') != final['selection_sha256'] or
                            not isinstance(audit.get('rows'), list) or len(audit['rows']) != 3):
                        raise ValueError('Guarded final audit binding mismatch')
                    store = ReceiptStore(root)
                    selection = json.loads((directory / 'selection.json').read_text(encoding='utf-8'))
                    receipt = store._validate(selection['protocol'], final['evaluation_id'], final['owner_nonce'])
                    if receipt['status'] == 'evaluated':
                        memory, disk = guard._resources(root)
                        if (memory < 3 * guard.GIB or disk < 20 * guard.GIB or
                                guard.psutil.Process(os.getpid()).memory_info().rss > 10 * guard.GIB or
                                time.monotonic() - stage_started >= 4 * 3600):
                            raise RuntimeError('Resources insufficient for finalization')
                        output = root / 'artifacts/final_test/runs' / final['evaluation_id']
                        worker_path, audit_path = output / 'dynamic_worker_evidence.json', output / 'dynamic_audit.json'
                        _write_atomic(worker_path, {'kind': 'dynamic_engine_worker', 'guard': evidence,
                                                   'audit_guard': audit_guard})
                        _write_atomic(audit_path, audit)
                        store.complete_by_guard(selection['protocol'], final['evaluation_id'], final['owner_nonce'],
                                                worker_path.relative_to(root).as_posix(), audit_path.relative_to(root).as_posix())
                    elif receipt['status'] != 'completed':
                        raise ValueError('Final receipt cannot be completed')
                    print('\nFinal TEST:', flush=True)
                    _write_table(directory / 'test_06.csv', audit['rows'])
        print(f'Elapsed: {time.monotonic() - started:.1f}s', flush=True)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        try:
            if record is not None:
                with state.run_lock(root, run_id):
                    _fail_owned_receipt(root, state.load_run(root, run_id))
        except Exception as failure:
            print(f'Could not record receipt failure: {failure}', file=sys.stderr)
        print(f'Reproduction refused: {error}', file=sys.stderr)
        return 1


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run a fresh full reproduction or an explicit stage')
    parser.add_argument('--preflight', action='store_true', help='check inputs and holdout receipt without writing')
    parser.add_argument('--stage', choices=('prepare', '04', '05', '06'))
    parser.add_argument('--run-id', help='explicit safe run label')
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[1]
    if args.preflight:
        if args.stage or args.run_id:
            parser.error('--preflight cannot be combined with stage or run ID')
        result = collect_preflight(root)
        print(json.dumps(result, indent=2))
        return 0 if result['ready'] else 1
    if args.stage and not args.run_id:
        parser.error('--stage requires --run-id')
    run_id = args.run_id or 'run-' + uuid.uuid4().hex[:12]
    stages = (args.stage,) if args.stage else ('prepare', '04', '05', '06')
    return run_pipeline(root, run_id, stages=stages)


if __name__ == '__main__':
    raise SystemExit(main())
