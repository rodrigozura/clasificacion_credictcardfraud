"""Owned, fail-closed run records; checksums detect accidental mutations."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import uuid


def _directory(root, run_id):
    if not isinstance(run_id, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', run_id):
        raise ValueError('Invalid run ID')
    if run_id.upper() in {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)), *(f'LPT{i}' for i in range(1, 10))}:
        raise ValueError('Reserved run ID')
    base = Path(root).resolve() / 'artifacts' / 'reproduction'
    path = base / run_id
    if any(p.is_symlink() for p in (base.parent, base, path)) or path.resolve().parent != base.resolve():
        raise ValueError('Run path escapes reproduction directory')
    return path


def _digest(record):
    return hashlib.sha256(json.dumps(record, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _write(path, record):
    envelope = {'record': record, 'sha256': _digest(record)}
    temp = path.with_name('state.' + uuid.uuid4().hex + '.tmp')
    with temp.open('x', encoding='utf-8') as stream:
        json.dump(envelope, stream, sort_keys=True, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def create_run(root, run_id, sources):
    path = _directory(root, run_id)
    path.mkdir(parents=True, exist_ok=False)
    record = {'version': 1, 'run_id': run_id, 'invocation_id': uuid.uuid4().hex,
              'phase': 'preparing', 'sources': sources, 'prerequisites': {}}
    _write(path / 'state.json', record)
    return record


def load_run(root, run_id):
    path = _directory(root, run_id)
    try:
        if (path / 'state.json').is_symlink():
            raise ValueError('Run record cannot be a symbolic link')
        envelope = json.loads((path / 'state.json').read_text(encoding='utf-8'))
        record = envelope['record']
        if (set(envelope) != {'record', 'sha256'} or envelope['sha256'] != _digest(record)
                or set(record) not in ({'version', 'run_id', 'invocation_id', 'phase', 'sources', 'prerequisites'},
                                       {'version', 'run_id', 'invocation_id', 'phase', 'sources', 'prerequisites', 'development'})
                or record['version'] != 1 or record['run_id'] != run_id
                or not re.fullmatch(r'[0-9a-f]{32}', record['invocation_id'])
                or record['phase'] not in ('preparing', 'prepared')
                or not isinstance(record['sources'], dict) or not record['sources']
                or not isinstance(record['prerequisites'], dict)
                or any(not isinstance(k, str) or not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v)
                       for mapping in (record['sources'], record['prerequisites']) for k, v in mapping.items())
                or (record['phase'] == 'preparing' and record['prerequisites'])
                or (record['phase'] == 'prepared' and not record['prerequisites'])
                or ('development' in record and not isinstance(record['development'], dict))):
            raise ValueError('Invalid run record')
        return record
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid or missing run record') from exc


def complete_run(root, run_id, prerequisites):
    record = load_run(root, run_id)
    if record['phase'] != 'preparing':
        raise ValueError('Run is not preparing')
    record['phase'] = 'prepared'
    record['prerequisites'] = prerequisites
    _write(_directory(root, run_id) / 'state.json', record)
    return record


@contextmanager
def run_lock(root, run_id):
    path = _directory(root, run_id) / 'lock'
    with path.open('x', encoding='utf-8') as stream:
        stream.write(uuid.uuid4().hex)
    try:
        yield
    finally:
        path.unlink()
