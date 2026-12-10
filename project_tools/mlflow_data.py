"""Back up and remove only local generated training data.

All writers must be stopped before backup or reset; this tool cannot lock them.
"""
import argparse
import hashlib
import os
import shutil
import sqlite3
import stat
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).absolute().parents[1]
_TARGETS = (Path('artifacts/training'), Path('artifacts/rf_xgb_adjustments'))
_BACKUPS = Path('backups/mlflow')
_TOKEN = 'DELETE_MLFLOW_DATA'


def _check_path(path):
    """Inspect each existing component before resolving any component."""
    path = Path(os.path.abspath(path))
    for component in reversed((path, *path.parents)):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
            raise ValueError(f'Unsafe link or reparse point: {component}')
    return path


def _within(root, path):
    root = _check_path(root).resolve(strict=True)
    path = _check_path(path).resolve(strict=False)
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes project root: {path}')
    return path


def _validate(root):
    root = _check_path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('Project root is not a directory')
    for marker in ('README.md', 'configs/training.json'):
        path = _within(root, root / marker)
        if not path.is_file():
            raise ValueError(f'Missing project marker: {marker}')
    for relative in (*_TARGETS, _BACKUPS):
        path = _within(root, root / relative)
        if path.exists() and not path.is_dir():
            raise ValueError(f'Expected directory: {path}')
    backup = _within(root, root / _BACKUPS)
    for relative in _TARGETS:
        if backup.is_relative_to(_within(root, root / relative)):
            raise ValueError('Backup directory is inside a target')
    return root


def _inventory(root):
    files = {}
    directories = set()
    for relative in _TARGETS:
        target = _within(root, root / relative)
        if not target.exists():
            continue
        def visit(directory):
            _within(root, directory)
            directories.add(directory.relative_to(root).as_posix())
            with os.scandir(directory) as entries:
                for entry in entries:
                    path = _within(root, Path(entry.path))
                    info = path.lstat()
                    if stat.S_ISDIR(info.st_mode):
                        visit(path)
                    elif stat.S_ISREG(info.st_mode):
                        digest = hashlib.sha256()
                        with path.open('rb') as source:
                            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                                digest.update(chunk)
                        files[path.relative_to(root).as_posix()] = (info.st_size, digest.hexdigest())
                    else:
                        raise ValueError(f'Unsupported filesystem entry: {path}')
        visit(target)
    return files, directories


def status(*, _root=None):
    root = _validate(_ROOT if _root is None else _root)
    print(f'Project root: {root}')
    for relative in _TARGETS:
        path = root / relative
        print(f'Target: {path} ({"exists" if path.exists() else "missing"})')
    database = _within(root, root / 'artifacts/training/mlflow/mlflow.db')
    if database.exists():
        with sqlite3.connect(database.as_uri() + '?mode=ro', uri=True) as connection:
            count = connection.execute('SELECT COUNT(*) FROM runs').fetchone()[0]
        print(f'MLflow runs: {count}')
    else:
        print('MLflow database: not initialized')


def _archive(root, snapshot):
    files, directories = snapshot
    backup_dir = _within(root, root / _BACKUPS)
    backup_dir.mkdir(parents=True, exist_ok=True)
    _validate(root)
    name = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex + '.zip'
    archive = _within(root, backup_dir / name)
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as out:
        for directory in sorted(directories):
            out.writestr(directory + '/', b'')
        for relative in sorted(files):
            out.write(_within(root, root / relative), relative)
    with zipfile.ZipFile(archive, 'r') as saved:
        entries = saved.infolist()
        names = [entry.filename for entry in entries if not entry.is_dir()]
        if len(names) != len(set(names)) or set(names) != set(files):
            raise ValueError(f'Backup inventory mismatch; archive retained: {archive}')
        if saved.testzip() is not None:
            raise ValueError(f'Backup CRC failure; archive retained: {archive}')
        for name in names:
            digest = hashlib.sha256()
            size = 0
            with saved.open(name) as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b''):
                    size += len(chunk)
                    digest.update(chunk)
            if (size, digest.hexdigest()) != files[name]:
                raise ValueError(f'Backup content mismatch; archive retained: {archive}')
    return archive


def backup(*, stopped=False, _root=None):
    if not stopped:
        raise ValueError('Stop all writers and pass --stopped')
    root = _validate(_ROOT if _root is None else _root)
    snapshot = _inventory(root)
    if not snapshot[1]:
        print('Nothing to back up')
        return None
    archive = _archive(root, snapshot)
    print(f'Verified backup: {archive}')
    return archive


def reset(*, confirm=None, stopped=False, _root=None):
    if confirm is None and not stopped:
        root = _validate(_ROOT if _root is None else _root)
        print('Plan only; no files will be changed:')
        for target in _TARGETS:
            print(f'  {root / target}')
        return None
    if confirm != _TOKEN or not stopped:
        raise ValueError('Reset requires --confirm DELETE_MLFLOW_DATA and --stopped')
    root = _validate(_ROOT if _root is None else _root)
    snapshot = _inventory(root)
    if not snapshot[1]:
        print('Nothing to delete')
        return None
    archive = _archive(root, snapshot)
    _validate(root)
    if _inventory(root) != snapshot:
        raise ValueError(f'Targets changed after backup; no deletion performed: {archive}')
    for target in _TARGETS:
        path = _within(root, root / target)
        if path.exists():
            try:
                shutil.rmtree(path)
            except OSError as exc:
                raise OSError(f'Reset may be partial; stop all writers. Backup: {archive}. {exc}') from exc
    print(f'Reset complete; verified backup: {archive}')
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('status')
    backup_parser = commands.add_parser('backup')
    backup_parser.add_argument('--stopped', action='store_true')
    reset_parser = commands.add_parser('reset')
    reset_parser.add_argument('--stopped', action='store_true')
    reset_parser.add_argument('--confirm')
    args = parser.parse_args()
    try:
        if args.command == 'status':
            status()
        elif args.command == 'backup':
            backup(stopped=args.stopped)
        else:
            reset(confirm=args.confirm, stopped=args.stopped)
    except (OSError, ValueError, sqlite3.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
