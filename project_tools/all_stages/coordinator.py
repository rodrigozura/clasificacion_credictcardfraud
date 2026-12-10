"""Create an owned session and supervise its worker without publishing success."""
import json
import os
from pathlib import Path
import secrets
import sys
import uuid

from .console import Progress
from .contracts import InvocationPaths
from .preflight import collect_preflight
from .supervisor import supervise


def run_supervised(root, timeout_hours=4, stream=None):
    root = Path(root).resolve()
    stream = sys.stdout if stream is None else stream
    report = collect_preflight(root, timeout_hours)
    if not report['ready']:
        raise ValueError('Preflight did not pass; no invocation was created')
    stream.write('Warning: 110 fits and 132 runs; BART alone historically exceeded two hours. '
                 'This invocation uses a private database.\n')
    stream.flush()
    paths = InvocationPaths(root / 'artifacts/full_pipeline', uuid.uuid4().hex)
    nonce = secrets.token_hex(32)
    paths.root.mkdir(parents=True, exist_ok=False)
    (paths.root / 'logs').mkdir()
    owner = {'root': str(root), 'invocation_id': paths.invocation_id,
             'parent_pid': os.getpid(), 'nonce': nonce}
    with (paths.root / 'owner.json').open('x', encoding='utf-8') as file:
        json.dump(owner, file, allow_nan=False)
    progress = Progress(stream=stream)
    command = [sys.executable, '-m', 'project_tools.run_all_stages',
               '--internal-worker', paths.invocation_id, '--internal-nonce', nonce]
    guard = supervise(command, root=root, paths=paths, timeout_hours=timeout_hours,
                      stream=stream, progress=progress)
    return {'paths': paths, 'guard': guard, 'result_path': paths.root / 'worker_result.json',
            'nonce': nonce, 'progress': progress}
