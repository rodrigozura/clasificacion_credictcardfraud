"""Notebook orchestration for the owned, one-shot final evaluation."""
import csv
import importlib.metadata
import json
import os
import platform
import tempfile
from pathlib import Path

from project_tools.all_stages.fingerprints import capture_sources, fingerprint_files
from project_tools.all_stages.stages import load_current_inputs
from project_tools.final_test.protocol import notebook_digest, protocol_digest, resolve_protocol
from project_tools.final_test.receipt import ReceiptStore


def _auditor():
    # No production fallback: the independent auditor must exist before a claim.
    from project_tools.final_test.audit import verify_evaluation
    return verify_evaluation


def _versions():
    packages = ('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib', 'mlflow',
                'matplotlib', 'xgboost', 'stochtree', 'threadpoolctl')
    return {'python': platform.python_version(),
            **{name: importlib.metadata.version(name) for name in packages}}


def _snapshot(root):
    sources = capture_sources(root)
    files = list((root / 'project_tools/final_test').glob('*.py'))
    entry = root / 'project_tools/evaluate_top3.py'
    if entry.is_file():
        files.append(entry)
    sources.update(fingerprint_files(files))
    notebook = json.loads((root / '06_evaluacion_final_test.ipynb').read_text(encoding='utf-8'))
    return sources, notebook_digest(notebook), _versions()


def _write_atomic(path, value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, indent=2)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            name = stream.name
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f'Evidence already exists: {path.name}')
        os.replace(name, path)
    finally:
        if name and os.path.exists(name):
            os.unlink(name)


def _owner(root):
    evaluation_id = os.environ.get('FINAL_TEST_EVALUATION_ID')
    nonce = os.environ.get('FINAL_TEST_OWNER_NONCE')
    ReceiptStore._owner(evaluation_id, nonce)
    runs = (root / 'artifacts/final_test/runs').resolve()
    output = (runs / evaluation_id).resolve()
    if not runs.is_relative_to(root) or output.parent != runs or not output.is_dir():
        raise ValueError('Missing owned evaluation directory; human review required')
    owner = json.loads((output / 'owner.json').read_text(encoding='utf-8'))
    if (owner.get('evaluation_id') != evaluation_id or owner.get('owner_nonce') != nonce or
            owner.get('root') != str(root)):
        raise ValueError('Owner binding mismatch; human review required')
    return evaluation_id, nonce, output


def _csv(path, rows):
    if not rows:
        raise ValueError('Missing result rows')
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def evaluate_from_notebook(root):
    """Evaluate once under an owned guard, or audit and show completed results."""
    verify = _auditor()
    root = Path(root).resolve()
    protocol = resolve_protocol(root)
    store = ReceiptStore(root)
    existing = store.read()
    if existing is not None:
        completed = store.load_completed(protocol)
        verify(root, completed['evaluation_id'])
        path = root / 'artifacts/final_test/runs' / completed['evaluation_id'] / 'result.json'
        return json.loads(path.read_text(encoding='utf-8'))

    evaluation_id, nonce, output = _owner(root)
    sources, notebook_hash, versions = _snapshot(root)
    context = load_current_inputs(root)
    manifest = {'evaluation_id': evaluation_id, 'protocol_sha256': protocol_digest(protocol),
                'notebook_digest': notebook_hash, 'source_sha256': sources, 'versions': versions,
                'data_identity': protocol['data'],
                'selected_cv_evidence': {m['config_id']: m['selection_evidence'] for m in protocol['models']},
                'roles': {m['config_id']: m['role'] for m in protocol['models']},
                'prediction_rule': protocol['prediction_rule']}
    store.claim(protocol, evaluation_id, nonce)
    try:
        _write_atomic(output / 'protocol.json', protocol)
        _write_atomic(output / 'execution_manifest.json', manifest)
        from project_tools.final_test.fitting import fit_models
        from project_tools.final_test.scoring import evaluate_models
        bundle = fit_models(context, protocol, output)
        ids = [m['config_id'] for m in protocol['models']]
        if len(ids) != 3 or len(set(ids)) != 3 or set(bundle['models']) != set(ids):
            raise ValueError('Expected exactly three fitted models')
        _write_atomic(output / 'fit_bundle.json', bundle)
        models = {key: bundle['models'][key]['model_path'] for key in ids}
        store.mark_fitted(protocol, evaluation_id, nonce, models)
        store.mark_consumed(protocol, evaluation_id, nonce)
        result = evaluate_models(context, protocol, bundle, output, store, evaluation_id, nonce)
        _csv(output / 'summary.csv', result['summary'])
        _csv(output / 'confusion.csv', result['confusion'])
        store.mark_evaluated(protocol, evaluation_id, nonce, result['paths']['predictions'], result['paths']['results'])
        verify(root, evaluation_id)
        return result
    except Exception as error:
        try:
            store.fail(protocol, evaluation_id, nonce)
        except Exception as failure:
            error.add_note(f'Could not record failure state: {failure}; human review required')
        raise
