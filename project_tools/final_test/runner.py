"""Launch and finalize a single owned final-test notebook worker."""
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import time
import uuid
from pathlib import Path

from project_tools.final_test import guard
from project_tools.final_test.preflight import collect_preflight
from project_tools.final_test.receipt import ReceiptStore
from project_tools.final_test.protocol import notebook_digest


def launch(root, protocol, stream=None):
    root = Path(root).resolve()
    if not collect_preflight(root)['ready'] or ReceiptStore(root).read() is not None:
        raise ValueError('Fresh evaluation is not ready; human review required')
    evaluation_id, owner_nonce = uuid.uuid4().hex, uuid.uuid4().hex
    runs = root / 'artifacts' / 'final_test' / 'runs'
    if runs.resolve() != runs:
        raise ValueError('Invalid run directory')
    run_dir = runs / evaluation_id
    run_dir.mkdir(parents=True, exist_ok=False)
    owner = {'root': str(root), 'evaluation_id': evaluation_id,
             'owner_nonce': owner_nonce, 'pid': os.getpid(),
             'process_create_time': guard.psutil.Process(os.getpid()).create_time()}
    with (run_dir / 'owner.json').open('x', encoding='utf-8') as handle:
        json.dump(owner, handle, allow_nan=False)
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8',
               FINAL_TEST_EVALUATION_ID=evaluation_id, FINAL_TEST_OWNER_NONCE=owner_nonce)
    command = [sys.executable, '-m', 'project_tools.evaluate_top3', '--internal-notebook',
               evaluation_id, '--internal-nonce', owner_nonce]
    try:
        evidence = guard.run_guarded(command, root=root, run_dir=run_dir, env=env,
                                     timeout_seconds=3600, stream=stream)
    except (Exception, KeyboardInterrupt) as exc:
        try:
            _write_evidence(run_dir / 'guard.json', {'finalization_error': type(exc).__name__})
            store = ReceiptStore(root)
            receipt = store.read()
            if receipt and (receipt.get('evaluation_id'), receipt.get('owner_nonce')) == (evaluation_id, owner_nonce) and receipt.get('status') in ('claimed', 'fitted', 'consumed', 'evaluated'):
                store.fail(protocol, evaluation_id, owner_nonce)
        except Exception:
            pass
        raise
    return {'root': root, 'protocol': protocol, 'evaluation_id': evaluation_id,
            'owner_nonce': owner_nonce, 'run_dir': run_dir, 'guard': evidence,
            'worker_result_path': run_dir / 'notebook_result.json'}


def _write_evidence(path, value):
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.evidence-', delete=False) as handle:
            name = handle.name
            json.dump(value, handle, allow_nan=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def display(audit, stream):
    print(json.dumps({'summary': audit['summary'], 'confusion': audit['confusion'],
                      'paths': audit['paths'], 'artifact_uris': audit.get('artifact_uris', {}),
                      'source_sha256': audit.get('source_sha256', {})}, indent=2, allow_nan=False), file=stream)


def finish(context, stream=None):
    """Seal only after clean guard execution and independent read-only verification."""
    stream = sys.stdout if stream is None else stream
    root, protocol = context['root'], context['protocol']
    eid, nonce, run = context['evaluation_id'], context['owner_nonce'], context['run_dir']
    evidence = context['guard']
    store = ReceiptStore(root)
    sealed = False
    owned = False
    try:
        from project_tools.final_test.audit import verify_evaluation
        if (root.resolve() != root or run != root / 'artifacts/final_test/runs' / eid or
                run.resolve() != run or context['worker_result_path'] != run / 'notebook_result.json'):
            raise ValueError('Invalid owned run')
        owner = json.loads((run / 'owner.json').read_text(encoding='utf-8'))
        if (owner.get('root'), owner.get('evaluation_id'), owner.get('owner_nonce')) != (str(root), eid, nonce):
            raise ValueError('Owner mismatch')
        owned = True
        if evidence['exit_code'] != 0 or evidence['reason'] is not None or evidence['cleanup_errors']:
            raise ValueError('Guard reported failure')
        result_path = context['worker_result_path']
        if result_path.resolve() != result_path or not result_path.is_file():
            raise ValueError('Invalid notebook evidence')
        worker = json.loads(result_path.read_text(encoding='utf-8'))
        result = worker['result']
        executed = run / 'executed_notebook.ipynb'
        if (worker['owner_nonce'] != nonce or result['evaluation_id'] != eid or
                Path(result['notebook_path']) != executed or executed.resolve() != executed or
                hashlib.sha256(executed.read_bytes()).hexdigest() != result['notebook_sha256']):
            raise ValueError('Notebook evidence mismatch')
        manifest = json.loads((run / 'execution_manifest.json').read_text(encoding='utf-8'))
        root_nb = json.loads((root / '06_evaluacion_final_test.ipynb').read_text(encoding='utf-8'))
        if (notebook_digest(root_nb) != manifest['notebook_digest'] or
                result['code_digest'] != manifest['notebook_digest'] or
                notebook_digest(json.loads(executed.read_text(encoding='utf-8'))) != manifest['notebook_digest']):
            raise ValueError('Notebook functional digest mismatch')
        audit = verify_evaluation(root, eid)
        if (audit.get('status') != 'verified' or audit.get('evaluation_id') != eid or
                audit.get('model_count') != 3 or audit.get('run_count') != 3):
            raise ValueError('Audit did not verify exactly three models and runs')
        _write_evidence(run / 'audit.json', audit)
        _write_evidence(run / 'guard.json', evidence)
        memory, disk = guard._resources(root)
        rss = guard.psutil.Process(os.getpid()).memory_info().rss
        deadline = evidence['finished_at'] + evidence['remaining_seconds']
        if (not math.isfinite(deadline) or time.monotonic() > deadline or memory < 3 * guard.GIB or
                disk < 20 * guard.GIB or rss > 10 * guard.GIB):
            raise ValueError('Final resource or deadline boundary exceeded')
        store.complete_by_guard(protocol, eid, nonce, result_path.relative_to(root).as_posix(),
                                (run / 'audit.json').relative_to(root).as_posix())
        sealed = True
    except (Exception, KeyboardInterrupt) as exc:
        try:
            receipt = store.read()
            if receipt and (receipt.get('evaluation_id'), receipt.get('owner_nonce'), receipt.get('status')) == (eid, nonce, 'completed'):
                return 0
            if owned:
                _write_evidence(run / 'guard.json', {**evidence, 'finalization_error': type(exc).__name__ + ': ' + str(exc)})
            if receipt and (receipt.get('evaluation_id'), receipt.get('owner_nonce')) == (eid, nonce) and receipt.get('status') in ('claimed', 'fitted', 'consumed', 'evaluated'):
                store.fail(protocol, eid, nonce)
        except Exception:
            pass
        try:
            print(f'Final evaluation failed: {type(exc).__name__}: {exc}', file=stream)
        except (BrokenPipeError, KeyboardInterrupt):
            pass
        return 130 if isinstance(exc, KeyboardInterrupt) or evidence.get('exit_code') == 130 else 1
    if sealed:
        try:
            display(audit, stream)
        except (BrokenPipeError, KeyboardInterrupt):
            pass
    return 0


def _owned_parent(pid, created):
    if pid == os.getppid():
        return True
    if sys.platform != 'win32' or isinstance(created, bool) or not isinstance(created, (int, float)):
        return False
    try:
        wrapper = guard.psutil.Process(os.getppid())
        owner = wrapper.parent()
        return (Path(wrapper.exe()).resolve() == Path(sys.executable).resolve() and
                owner is not None and owner.pid == pid and owner.create_time() == created)
    except (guard.psutil.Error, OSError, ValueError):
        return False


def run_worker(root, evaluation_id, owner_nonce):
    root = Path(root).resolve()
    if (not isinstance(evaluation_id, str) or not re.fullmatch(r'[0-9a-f]{32}', evaluation_id)
            or not isinstance(owner_nonce, str) or not re.fullmatch(r'[0-9a-f]{32}', owner_nonce)
            or os.environ.get('FINAL_TEST_EVALUATION_ID') != evaluation_id
            or os.environ.get('FINAL_TEST_OWNER_NONCE') != owner_nonce):
        raise ValueError('Invalid worker ownership')
    runs = root / 'artifacts' / 'final_test' / 'runs'
    run_dir = runs / evaluation_id
    if runs.resolve() != runs or run_dir.resolve() != run_dir or not run_dir.is_dir():
        raise ValueError('Invalid worker ownership')
    owner = json.loads((run_dir / 'owner.json').read_text(encoding='utf-8'))
    pid = owner.get('pid')
    if (owner.get('root') != str(root) or owner.get('evaluation_id') != evaluation_id
            or owner.get('owner_nonce') != owner_nonce or isinstance(pid, bool)
            or not isinstance(pid, int) or pid <= 0 or not _owned_parent(pid, owner.get('process_create_time'))):
        raise ValueError('Invalid worker ownership')
    from project_tools.final_test.notebook import execute_notebook
    try:
        result = execute_notebook(root, evaluation_id, owner_nonce)
    except Exception as exc:
        exc.worker_stage = 'notebook execute'
        raise
    encoded = json.dumps({'result': result, 'owner_nonce': owner_nonce}, allow_nan=False)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=run_dir,
                                         prefix='.notebook_result-', delete=False) as handle:
            name = handle.name
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, run_dir / 'notebook_result.json')
    finally:
        if name and os.path.exists(name):
            os.unlink(name)
