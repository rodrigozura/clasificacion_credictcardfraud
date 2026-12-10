"""Publish only evidence independently verified by the parent process."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import uuid

from .console import format_results
from .validate_result import validate_result


def _atomic_write(path, data):
    temporary = path.parent / f'.{path.name}.{uuid.uuid4().hex}.tmp'
    try:
        with temporary.open('xb') as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _partial_rows(context):
    paths = context['paths']
    rows = []
    try:
        owner = json.loads((paths.root / 'owner.json').read_text(encoding='utf-8'))
        if (owner.get('invocation_id') != paths.invocation_id or owner.get('nonce') != context['nonce']
                or owner.get('root') != str(paths.full_pipeline_root.parent.parent)):
            return rows
    except (OSError, ValueError, KeyError, TypeError):
        return rows
    for event in context['guard'].get('completed_events', []):
        try:
            stage = event['stage']
            if stage not in ('001', '002', '003') or event['event'] != 'stage_completed' or event['invocation_id'] != paths.invocation_id:
                continue
            proof_path = Path(event['proof_path'])
            batch = paths.validate_batch(stage, event['batch_id'], proof_path.parent)
            if (proof_path.resolve() != batch / 'proof.json' or
                    (batch / 'manifest.json').resolve() != batch / 'manifest.json'):
                continue
            proof_bytes = proof_path.read_bytes()
            manifest_bytes = (batch / 'manifest.json').read_bytes()
            if (hashlib.sha256(proof_bytes).hexdigest() != event['proof_sha256'] or
                    hashlib.sha256(manifest_bytes).hexdigest() != event['manifest_sha256']):
                continue
            proof, manifest = json.loads(proof_bytes), json.loads(manifest_bytes)
            candidate = proof['rows']
            if (proof['stage'] != stage or proof['invocation_id'] != paths.invocation_id or
                    proof['batch_id'] != event['batch_id'] or manifest['batch_id'] != event['batch_id'] or
                    proof['manifest_sha256'] != event['manifest_sha256'] or
                    len(candidate) != event['row_count'] or
                    any(row['Stage'] != stage or row['BatchID'] != event['batch_id'] for row in candidate)):
                continue
            format_results(candidate, partial=True)
            rows.extend(candidate)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(rows, key=lambda row: row['Stage'])


def finalize_run(supervised_context, *, stream=None):
    stream = sys.stdout if stream is None else stream
    paths, guard = supervised_context['paths'], supervised_context['guard']
    progress = supervised_context.get('progress')
    committed = False
    marker_data = None
    provisional = [paths.root / 'results.csv', paths.root / 'guard.json']
    absent_before = {path for path in provisional if not path.exists()}
    try:
        if guard.get('reason') == 'Interrupted by user':
            raise KeyboardInterrupt
        result = validate_result(supervised_context)
        table = format_results(result['rows'])
        csv_stream = io.StringIO(newline='')
        writer = csv.DictWriter(csv_stream, fieldnames=list(result['rows'][0]))
        writer.writeheader()
        writer.writerows(result['rows'])
        result.update({'status': 'complete', 'invocation_id': paths.invocation_id, 'guard': guard})
        _atomic_write(paths.root / 'results.csv', csv_stream.getvalue().encode('utf-8'))
        _atomic_write(paths.root / 'guard.json', json.dumps(guard, indent=2, allow_nan=False).encode('utf-8'))
        marker_data = json.dumps(result, indent=2, allow_nan=False).encode('utf-8')
        _atomic_write(paths.root / 'complete.json', marker_data)
        committed = True
        stream.write(table + '\n')
        if progress is not None:
            progress.finish_success()
        stream.write(f'Private database: {result["private_store_URI"]}\nResults: {paths.root / "results.csv"}\nWorker log: {paths.root / "logs" / "worker.log"}\n')
        stream.flush()
        return 0
    except (Exception, KeyboardInterrupt) as error:
        if not committed and marker_data is not None:
            try:
                committed = (paths.root / 'complete.json').read_bytes() == marker_data
            except OSError:
                pass
        if committed:
            try:
                sys.stderr.write(f'Run completed, but display failed: {error}. Results: {paths.root / "results.csv"}; marker: {paths.root / "complete.json"}\n')
            except (Exception, KeyboardInterrupt):
                pass
            return 0
        reason = guard.get('reason') or str(error) or 'Interrupted by user'
        if isinstance(error, KeyboardInterrupt):
            for path in absent_before:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    pass
        if not isinstance(error, KeyboardInterrupt):
            try:
                failure_guard = dict(guard, publication_error=reason)
                _atomic_write(paths.root / 'guard.json', json.dumps(failure_guard, indent=2, allow_nan=False).encode('utf-8'))
            except (OSError, ValueError, TypeError):
                pass
        try:
            if progress is not None and not progress.stopped and not progress.finished:
                progress.stop()
            stream.write(format_results(_partial_rows(supervised_context), partial=True) + '\n')
            stream.write(f'Stopped: {reason}\nInvocation: {paths.root}\nWorker log: {paths.root / "logs" / "worker.log"}\n')
            stream.flush()
        except (Exception, KeyboardInterrupt):
            pass
        return 130 if isinstance(error, KeyboardInterrupt) else 1
