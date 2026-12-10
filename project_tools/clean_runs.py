"""Plan or delete explicitly scoped generated runs; stop all writers first."""
import argparse
import os
import shutil
import stat
from pathlib import Path

_ROOT = Path(__file__).absolute().parents[1]
_TARGETS = tuple(Path(p) for p in (
    'artifacts/training', 'artifacts/rf_xgb_adjustments',
    'artifacts/stage3_comparison', 'artifacts/full_pipeline',
    'artifacts/final_test/runs', 'artifacts/final_test/recovery',
))
_BACKUP = Path('backups/mlflow')
_TOKEN = 'DELETE_GENERATED_RUNS'


def _check_path(path):
    path = Path(os.path.abspath(path))
    for part in reversed((path, *path.parents)):
        try:
            info = part.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400):
            raise ValueError(f'Unsafe link or reparse point: {part}')
    return path


def _within(root, path):
    path = _check_path(path).resolve(strict=False)
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes project root: {path}')
    return path


def _validate_root(root):
    root = _check_path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f'Project root is not a directory: {root}')
    for marker in ('README.md', 'configs/training.json'):
        if not _within(root, root / marker).is_file():
            raise ValueError(f'Missing project marker: {marker}')
    return root


def _inspect(root, relative):
    path = _within(root, root / relative)
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False, 0
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f'Expected directory: {path}')
    count = 0
    def visit(directory):
        nonlocal count
        with os.scandir(directory) as entries:
            for entry in entries:
                child = _within(root, Path(entry.path))
                info = child.lstat()
                if stat.S_ISDIR(info.st_mode):
                    visit(child)
                elif stat.S_ISREG(info.st_mode):
                    count += 1
                else:
                    raise ValueError(f'Unsupported filesystem entry: {child}')
    visit(path)
    return True, count


def clean(*, confirm=None, stopped=False, include_backups=False, _root=None):
    if (confirm is not None or stopped) and (confirm != _TOKEN or not stopped):
        raise ValueError('Deletion requires --confirm DELETE_GENERATED_RUNS and --stopped')
    root = _validate_root(_ROOT if _root is None else _root)
    targets = _TARGETS + ((_BACKUP,) if include_backups else ())
    inventories = {target: _inspect(root, target) for target in targets}
    if confirm is None:
        print('Plan only; no files will be changed:')
        for target, (exists, count) in inventories.items():
            print(f'  {root / target} ({count} files)' if exists else f'  {root / target} (missing)')
        print('Kept: code, notebooks, CSV, environment, artifacts/splits, artifacts/preparation, artifacts/final_test/holdout_receipt.json')
        if not include_backups:
            print(f'Kept: {root / _BACKUP}')
        return
    removed = []
    for target in targets:
        path = root / target
        try:
            exists, _ = _inspect(root, target)
            if exists:
                shutil.rmtree(path)
                removed.append(str(path))
                print(f'Removed: {path}')
        except (OSError, ValueError) as exc:
            raise RuntimeError(f'Failed target: {path}; already removed: {", ".join(removed) or "none"}; deletion may be partial: {exc}') from exc
    if not removed:
        print('Nothing to delete')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--confirm')
    parser.add_argument('--stopped', action='store_true', help='attest that all writers are stopped')
    parser.add_argument('--include-backups', action='store_true')
    args = parser.parse_args(argv)
    try:
        clean(confirm=args.confirm, stopped=args.stopped, include_backups=args.include_backups)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
