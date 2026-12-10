"""Compose read-only verification of a saved final-test evaluation."""
import json
import re
from pathlib import Path

from project_tools.all_stages.fingerprints import verify_sources
from project_tools.all_stages.stages import load_current_inputs
from project_tools.final_test.audit_models import verify_models_tracking
from project_tools.final_test.audit_predictions import verify_predictions
from project_tools.final_test.protocol import notebook_digest, protocol_digest, resolve_protocol
from project_tools.final_test.receipt import ReceiptStore


def verify_evaluation(root, evaluation_id=None):
    """Audit saved evidence without fitting, predicting, or changing the receipt."""
    root = Path(root).resolve()
    receipt = ReceiptStore(root).read()
    if not receipt or receipt.get('test_consumed') is not True or receipt.get('status') not in ('evaluated', 'completed'):
        raise ValueError('Receipt is not evaluated or completed')
    eid = receipt.get('evaluation_id') if evaluation_id is None else evaluation_id
    if not isinstance(eid, str) or not re.fullmatch(r'[0-9a-f]{32}', eid) or eid != receipt.get('evaluation_id'):
        raise ValueError('Evaluation identity mismatch')
    runs = root / 'artifacts/final_test/runs'
    run = runs / eid
    if runs.resolve() != runs or run.resolve() != run or not run.is_dir():
        raise ValueError('Invalid evaluation directory')

    def load(name):
        path = run / name
        if path.resolve() != path or not path.is_file():
            raise ValueError('Invalid evidence file')
        return json.loads(path.read_text(encoding='utf-8'))

    protocol = resolve_protocol(root)
    digest = protocol_digest(protocol)
    manifest = load('execution_manifest.json')
    result = load('result.json')
    bundle = load('fit_bundle.json')
    models = protocol['models']
    ids = [m['config_id'] for m in models]
    if (len(ids) != 3 or len(set(ids)) != 3 or receipt.get('protocol') != protocol or
            receipt.get('protocol_digest') != digest or load('protocol.json') != protocol or
            manifest.get('evaluation_id') != eid or manifest.get('protocol_sha256') != digest or
            result.get('evaluation_id') != eid or result.get('protocol_digest') != digest or
            manifest.get('data_identity') != protocol['data'] or
            manifest.get('roles') != {m['config_id']: m['role'] for m in models} or
            manifest.get('selected_cv_evidence') != {m['config_id']: m['selection_evidence'] for m in models} or
            manifest.get('prediction_rule') != protocol['prediction_rule'] or
            not isinstance(manifest.get('versions'), dict) or not manifest['versions'] or
            receipt.get('predictions') != result['paths']['predictions'] or
            receipt.get('results') != result['paths']['results']):
        raise ValueError('Protocol or manifest mismatch')
    notebook = json.loads((root / '06_evaluacion_final_test.ipynb').read_text(encoding='utf-8'))
    if notebook_digest(notebook) != manifest.get('notebook_digest'):
        raise ValueError('Notebook functional digest changed')
    sources = manifest['source_sha256']
    verify_sources(sources)
    context = load_current_inputs(root)
    predictions = verify_predictions(root, protocol, result, context)
    tracking = verify_models_tracking(root, protocol, result, bundle, context)
    verify_sources(sources)
    evidence = {'status': 'verified', 'evaluation_id': eid, 'summary': result['summary'],
                'confusion': result['confusion'], 'paths': result['paths'],
                'source_sha256': sources, **predictions, **tracking}
    json.dumps(evidence, allow_nan=False)
    return evidence
