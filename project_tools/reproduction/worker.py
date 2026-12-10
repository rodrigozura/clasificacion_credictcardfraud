"""Private stage worker bound to the parent-held run lock and source snapshot."""
import json
import os
import re
from pathlib import Path
import sys

from project_tools.reproduction import state
from project_tools.reproduce import source_snapshot


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 6:
        raise ValueError('Invalid worker invocation')
    root, run_id, stage, digest, token, parent = args
    root = Path(root).resolve()
    if not re.fullmatch(r'[0-9a-f]{32}', token):
        raise ValueError('Invalid lock token')
    from project_tools.final_test.runner import _owned_parent
    import psutil
    pid = int(parent)
    if (root != Path(__file__).resolve().parents[2] or
            not _owned_parent(pid, psutil.Process(pid).create_time())):
        raise ValueError('Invalid worker parent or root')
    directory = state._directory(root, run_id)
    if (directory / 'lock').read_text(encoding='utf-8') != token:
        raise ValueError('Run lock ownership mismatch')
    record = state.load_run(root, run_id)
    if state._digest(record['sources']) != digest or source_snapshot(root) != record['sources']:
        raise ValueError('Worker source binding mismatch')

    def emit(event):
        print('REPRO_EVENT ' + json.dumps(event, allow_nan=False), flush=True)

    if stage in ('04', '05'):
        from project_tools.reproduction.development import run_development
        result = run_development(root, record, stage, emit)
    elif stage == '06':
        from project_tools.reproduction.final import run_final
        result = run_final(root, record, emit)
    elif stage == 'audit06':
        from project_tools.reproduction.final import audit_final
        result = audit_final(root, record, emit)
    else:
        raise ValueError('Invalid worker stage')
    from project_tools.final_test.api import _write_atomic
    envelope = {'run_id': run_id, 'stage': stage, 'invocation_id': record['invocation_id'],
                'source_digest': digest, 'status': result['status']}
    if stage == 'audit06':
        envelope['audit'] = result
    _write_atomic(directory / f'worker_{stage}_{token}.json', envelope)
    emit({'event': 'worker_completed', 'stage': stage, 'invocation_id': record['invocation_id']})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
