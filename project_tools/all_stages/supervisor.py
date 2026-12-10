"""Guard one invocation-owned worker; never publish final success."""
import json
import math
from pathlib import Path
import queue
import re
import shutil
import subprocess
import threading
import time

import psutil

from .console import Progress

EVENT_PREFIX = 'ALL_STAGES_EVENT '
GIB = 1024 ** 3
STAGES = ('001', '002', '003')


def _stop(child, owned, errors):
    """Stop only identities observed in the worker's process tree."""
    try:
        root = psutil.Process(child.pid)
        if child.poll() is not None and child.pid not in owned:
            raise RuntimeError('Worker exited before its identity was captured')
        if child.pid in owned and root.create_time() != owned[child.pid]:
            raise RuntimeError('Worker PID was reused before cleanup')
        for process in [root, *root.children(recursive=True)]:
            owned[process.pid] = process.create_time()
    except psutil.NoSuchProcess:
        if child.poll() is None:
            errors.append('Worker disappeared during descendant enumeration')
    except Exception as error:
        errors.append(f'Descendant enumeration failed: {error}')
    if child.pid not in owned and child.poll() is None:
        try:
            child.terminate()
        except Exception as error:
            errors.append(f'Worker terminate failed: {error}')
    processes = []
    for pid, created in list(owned.items())[::-1]:
        try:
            process = psutil.Process(pid)
            if process.create_time() == created:
                process.terminate()
                processes.append(process)
        except psutil.NoSuchProcess:
            pass
        except Exception as error:
            errors.append(f'Terminate {pid}: {error}')
    try:
        _, alive = psutil.wait_procs(processes, timeout=3)
        for process in alive:
            try:
                if process.create_time() == owned[process.pid]:
                    process.kill()
            except psutil.NoSuchProcess:
                pass
            except Exception as error:
                errors.append(f'Kill {process.pid}: {error}')
        _, alive = psutil.wait_procs(alive, timeout=3)
        if alive:
            errors.append('Owned processes remained after kill')
    except Exception as error:
        errors.append(f'Cleanup wait failed: {error}')
    try:
        child.wait(timeout=3)
    except Exception as error:
        errors.append(f'Worker wait failed: {error}')


def supervise(command, *, root, paths, timeout_hours=4, stream, on_event=None,
              progress=None, clock=time.monotonic, interval=0.5):
    """Return sampled guard evidence, not a published pipeline result."""
    started = clock()
    result = {'exit_code': None, 'reason': None, 'last_stage': None,
              'completed_events': [], 'peak_rss_bytes': 0,
              'min_available_memory_bytes': None, 'min_free_disk_bytes': None,
              'duration_seconds': 0, 'cleanup_errors': []}
    child = None
    owned = {}
    progress = progress or Progress(stream=stream, clock=clock)
    current = None
    deadline = started
    batches = set()
    events = queue.Queue(maxsize=128)
    reader = None

    def resources():
        memory = psutil.virtual_memory().available
        disk = shutil.disk_usage(root).free
        for key, value in [('min_available_memory_bytes', memory), ('min_free_disk_bytes', disk)]:
            result[key] = value if result[key] is None else min(result[key], value)
        if memory < 3 * GIB:
            raise RuntimeError('Available memory below 3 GiB')
        if disk < 20 * GIB:
            raise RuntimeError('Free disk below 20 GiB')

    def read_output():
        try:
            with (Path(paths.root) / 'logs' / 'worker.log').open('a', encoding='utf-8') as log:
                for line in child.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith(EVENT_PREFIX):
                        events.put(('event', line[len(EVENT_PREFIX):]))
        except Exception as error:
            events.put(('error', str(error)))
        finally:
            events.put(('eof', None))

    try:
        if isinstance(timeout_hours, bool) or not isinstance(timeout_hours, (int, float)) or not math.isfinite(timeout_hours) or timeout_hours <= 0:
            raise ValueError('Stage timeout must be positive and finite')
        if not 0.2 <= interval <= 1:
            raise ValueError('Monitor interval must be between 0.2 and 1 second')
        root = Path(root).resolve()
        if paths.full_pipeline_root != (root / 'artifacts/full_pipeline').resolve() or paths.root.parent != paths.full_pipeline_root:
            raise ValueError('Invocation does not belong to project')
        resources()
        deadline = clock() + timeout_hours * 3600
        child = subprocess.Popen(command, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding='utf-8', errors='replace', shell=False)
        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        eof = False
        while True:
            code = child.poll()
            resources()
            if code is None:
                if clock() >= deadline:
                    raise RuntimeError('Stage timeout exceeded')
                try:
                    process = psutil.Process(child.pid)
                    processes = [process, *process.children(recursive=True)]
                    rss = 0
                    for process in processes:
                        try:
                            owned[process.pid] = process.create_time()
                            rss += process.memory_info().rss
                        except psutil.NoSuchProcess:
                            if process.pid == child.pid and child.poll() is None:
                                raise
                    result['peak_rss_bytes'] = max(result['peak_rss_bytes'], rss)
                    if rss > 10 * GIB:
                        raise RuntimeError('Owned process tree RSS exceeds 10 GiB')
                except psutil.NoSuchProcess:
                    if child.poll() is None:
                        raise RuntimeError('Cannot sample running worker tree')
            progress.tick()
            try:
                kind, payload = events.get(timeout=interval)
            except queue.Empty:
                if code is not None and eof:
                    break
                continue
            if kind == 'eof':
                eof = True
                if child.poll() is not None:
                    break
                continue
            if kind == 'error':
                raise RuntimeError(f'Worker output reader failed: {payload}')
            event = json.loads(payload)
            if not isinstance(event, dict) or event.get('invocation_id') != paths.invocation_id:
                raise ValueError('Invalid or stale worker event')
            kind, stage = event.get('event'), event.get('stage')
            if kind == 'stage_started':
                if current is not None or len(result['completed_events']) >= 3 or stage != STAGES[len(result['completed_events'])]:
                    raise ValueError('Unexpected stage start')
                current = stage
                result['last_stage'] = stage
                deadline = clock() + timeout_hours * 3600
            elif kind == 'stage_completed':
                if current is None or stage != current:
                    raise ValueError('Unexpected stage completion')
                batch_id = event.get('batch_id')
                proof_path = Path(event.get('proof_path', ''))
                batch = paths.validate_batch(stage, batch_id, proof_path.parent)
                if (batch_id in batches or proof_path.resolve() != batch / 'proof.json'
                        or not isinstance(event.get('proof_sha256'), str)
                        or not re.fullmatch(r'[0-9a-f]{64}', event['proof_sha256'])):
                    raise ValueError('Invalid stage proof binding')
                batches.add(batch_id)
                result['completed_events'].append(event)
                current = None
            elif kind == 'stage_failed':
                if current is None or stage != current:
                    raise ValueError('Unexpected stage failure')
                progress.event(event)
                if on_event:
                    on_event(event)
                raise RuntimeError(f"Stage {stage} failed: {event.get('error_type', 'worker error')}")
            else:
                raise ValueError('Unknown worker event')
            progress.event(event)
            if on_event:
                on_event(event)
        result['exit_code'] = child.poll()
        if result['exit_code'] != 0:
            raise RuntimeError(f"Worker exited with code {result['exit_code']}")
        if len(result['completed_events']) != 3 or current is not None:
            raise RuntimeError('Worker exited without all stage events')
    except KeyboardInterrupt:
        result['reason'] = 'Interrupted by user'
    except Exception as error:
        result['reason'] = f'{type(error).__name__}: {error}'
    finally:
        if result['reason']:
            if child is not None:
                _stop(child, owned, result['cleanup_errors'])
                result['exit_code'] = child.poll()
                if reader is not None:
                    while reader.is_alive():
                        try:
                            events.get_nowait()
                        except queue.Empty:
                            break
                    reader.join(timeout=1)
                    if reader.is_alive():
                        result['cleanup_errors'].append('Output reader did not finish; worker log may be incomplete')
            if not progress.stopped and not progress.finished:
                progress.stop()
            stream.write(f"Stopped: {result['reason']}\n")
            stream.flush()
        finished = clock()
        result['duration_seconds'] = max(0, finished - started)
        result['supervision_finished_at'] = finished
        result['stage_seconds_remaining'] = max(0, deadline - finished)
    return result
