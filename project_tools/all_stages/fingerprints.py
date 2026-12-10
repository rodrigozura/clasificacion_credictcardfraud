"""Read-only fingerprints of functional inputs for a full invocation."""
import hashlib
from pathlib import Path
import re


def fingerprint_files(paths):
    """Hash a nonempty collection of files, using absolute canonical paths."""
    resolved = sorted({Path(path).resolve() for path in paths})
    if not resolved:
        raise ValueError('At least one source file is required')
    result = {}
    for path in resolved:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        result[str(path)] = digest.hexdigest()
    return result


def capture_sources(root):
    """Capture current functional inputs before loading or running any stage."""
    root = Path(root).resolve()
    required = [root.parent / 'creditcard.csv', root / 'configs/training.json',
                root / 'rf_xgb_adjustments/configurations.json',
                root / 'artifacts/splits/academic_indices.csv',
                root / 'artifacts/splits/academic_manifest.json',
                root / 'artifacts/preparation/preparation_manifest.json',
                root / 'requirements.txt']
    for directory in ('scripts', 'rf_xgb_adjustments', 'stage3_comparison',
                      'project_tools/all_stages'):
        source_dir = root / directory
        files = list(source_dir.rglob('*.py'))
        if not files:
            raise ValueError(f'No Python sources in {source_dir}')
        required.extend(files)
    reproduction = root / 'project_tools/reproduction'
    if reproduction.exists():
        files = list(reproduction.rglob('*.py'))
        if not files:
            raise ValueError(f'No Python sources in {reproduction}')
        required.extend(files)
    entry = root / 'project_tools/run_all_stages.py'
    if entry.exists():
        required.append(entry)
    return fingerprint_files(required)


def verify_sources(snapshot):
    """Reject missing, malformed, or changed input snapshots."""
    if not isinstance(snapshot, dict) or not snapshot:
        raise ValueError('A nonempty source snapshot is required')
    for name, digest in snapshot.items():
        if (not isinstance(name, str) or not Path(name).is_absolute()
                or str(Path(name).resolve()) != name or not isinstance(digest, str)
                or not re.fullmatch(r'[0-9a-f]{64}', digest)):
            raise ValueError('Invalid source snapshot')
    try:
        actual = fingerprint_files(snapshot)
    except OSError as error:
        raise ValueError('A source file is missing or unreadable') from error
    if actual != snapshot:
        raise ValueError('Source snapshot changed')
