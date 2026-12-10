"""Read-only composition of validated input, record and saved-model audits."""

import json
from pathlib import Path

from stage3_comparison.inputs import load_stage3_inputs
from stage3_comparison.audit_models import audit_models
from stage3_comparison.audit_records import audit_records


def audit_saved_results(root=None, batch_id=None):
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    if batch_id is None:
        pointer = json.loads((root / 'artifacts/stage3_comparison/latest_comparison.json').read_text(encoding='utf-8'))
        batch_id = pointer['batch_id']
    else:
        pointer = None
    bundle = load_stage3_inputs(root)
    context = audit_records(root, batch_id, bundle['data'], bundle['indices'])
    manifest = context['manifest']
    if pointer is not None and pointer != manifest:
        raise ValueError('Latest pointer and manifest differ')
    if (manifest['source_batch_id'] != bundle['source_batch_id'] or
            manifest['provenance'] != bundle['provenance'] or
            manifest['reference_runs'] != bundle['reference_runs'] or
            manifest['versions'] != bundle['versions'] or
            any(manifest[key] != bundle[key] for key in ('source_snapshot', 'current_source_identity',
                'historical_provenance', 'historical_versions', 'provenance_differences',
                'version_differences', 'fold_training_row_sha256')) or
            any(manifest['source_sha256'].get(path) != digest
                for path, digest in bundle['source_snapshot'].items())):
        raise ValueError('Validated source input provenance mismatch')
    models = audit_models(context, bundle['data'], bundle['indices'])
    return {'status': 'verified', 'batch_id': batch_id, 'configurations': 7,
            'runs': 42, 'models': models, 'metrics': 'fold and summary verified'}
