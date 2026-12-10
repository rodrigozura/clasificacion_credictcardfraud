"""Monitor a single owned notebook worker without sealing its receipt."""
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time

import psutil

from project_tools.all_stages.supervisor import _stop

GIB = 1024 ** 3


def _resources(root):
    return psutil.virtual_memory().available, shutil.disk_usage(root).free


def _sample(child, owned):
    process = psutil.Process(child.pid)
    if child.pid in owned and process.create_time() != owned[child.pid]:
        raise RuntimeError('Worker PID was reused')
    rss = 0
    for item in [process, *process.children(recursive=True)]:
        try:
            owned[item.pid] = item.create_time()
            rss += item.memory_info().rss
        except psutil.NoSuchProcess:
            if item.pid == child.pid:
                raise
    return rss, owned


def run_guarded(command, *, root, run_dir, env, timeout_seconds=3600,
                stream=None, clock=time.monotonic, interval=0.5):
    """Return JSON-safe guard evidence and the remaining monotonic deadline budget."""
    stream = sys.stdout if stream is None else stream
    started = clock()
    result = {'exit_code': None, 'reason': None, 'duration_seconds': 0,
              'remaining_seconds': 0, 'finished_at': started,
              'peak_rss_bytes': 0, 'min_available_memory_bytes': None,
              'min_free_disk_bytes': None, 'cleanup_errors': []}
    child = None
    owned = {}
    interrupted = False

    def check_resources():
        memory, disk = _resources(root)
        for key, value in (('min_available_memory_bytes', memory),
                           ('min_free_disk_bytes', disk)):
            previous = result[key]
            result[key] = value if previous is None else min(previous, value)
        if memory < 3 * GIB:
            raise RuntimeError('Available memory below 3 GiB')
        if disk < 20 * GIB:
            raise RuntimeError('Free disk below 20 GiB')

    try:
        if (isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
            raise ValueError('Timeout must be positive and finite')
        if not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval <= 0:
            raise ValueError('Interval must be positive and finite')
        deadline = started + timeout_seconds
        check_resources()
        if clock() >= deadline:
            raise RuntimeError('Overall timeout exceeded')
        stream.write('Final evaluation notebook running...' + ('' if stream.isatty() else '\n'))
        stream.flush()
        with (Path(run_dir) / 'notebook_worker.log').open('ab') as log:
            child = subprocess.Popen(command, cwd=Path(root), env=dict(env), stdout=log,
                                     stderr=subprocess.STDOUT, shell=False)
            while True:
                code = child.poll()
                check_resources()
                now = clock()
                if now >= deadline:
                    raise RuntimeError('Overall timeout exceeded')
                if code is not None:
                    result['exit_code'] = code
                    if code != 0:
                        raise RuntimeError(f'Worker exited with code {code}')
                    break
                try:
                    rss, owned = _sample(child, owned)
                except psutil.NoSuchProcess:
                    if child.poll() is None:
                        raise RuntimeError('Cannot sample running worker tree')
                    continue
                result['peak_rss_bytes'] = max(result['peak_rss_bytes'], rss)
                if rss > 10 * GIB:
                    raise RuntimeError('Owned process tree RSS exceeds 10 GiB')
                if stream.isatty():
                    stream.write(f'\rFinal evaluation notebook running... {int(now-started)}s')
                    stream.flush()
                time.sleep(min(interval, max(0, deadline - now)))
    except KeyboardInterrupt:
        interrupted = True
        result['reason'] = 'Interrupted by user'
    except Exception as error:
        result['reason'] = f'{type(error).__name__}: {error}'
    finally:
        if result['reason'] and child is not None:
            _stop(child, owned, result['cleanup_errors'])
            result['exit_code'] = 130 if interrupted else child.poll()
        finished = clock()
        result['finished_at'] = finished
        result['duration_seconds'] = max(0, finished - started)
        result['remaining_seconds'] = max(0, started + (timeout_seconds if isinstance(timeout_seconds, (int, float)) and math.isfinite(timeout_seconds) else 0) - finished)
        prefix = '\r' if stream.isatty() else ''
        stream.write(f"{prefix}Final evaluation notebook stopped after {result['duration_seconds']:.1f}s\n")
        stream.flush()
    return result
