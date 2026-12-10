"""Read-only composition of saved final-test evidence checks."""
from copy import deepcopy
import argparse
import csv
import hashlib
import json
import os
import re
import uuid
from pathlib import Path

from project_tools.all_stages.fingerprints import verify_sources
from project_tools.all_stages.stages import load_current_inputs
from project_tools.final_test.audit_models import verify_models_tracking
from project_tools.final_test.audit_predictions import verify_predictions
from project_tools.final_test.protocol import notebook_digest, protocol_digest, resolve_protocol
from project_tools.final_test.receipt import ReceiptStore


def _sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _canonical(path):
    if path.resolve() != path:
        raise ValueError(f'Symlink or noncanonical input path: {path}')
    return path


def _inventory(root, sources):
    runs = _canonical(root / 'artifacts/final_test/runs')
    if not runs.is_dir():
        raise ValueError('Missing original runs directory')
    files = {}
    for directory, dirs, names in os.walk(runs, followlinks=False):
        base = Path(directory)
        for name in dirs + names:
            path = base / name
            _canonical(path)
            if path.is_symlink():
                raise ValueError('Symlink in original runs inventory')
        for name in names:
            path = base / name
            if not path.is_file():
                raise ValueError('Invalid original run input')
            files['root/' + path.relative_to(root).as_posix()] = _sha(path)
    inputs = [root / 'artifacts/final_test/holdout_receipt.json',
              root / '06_evaluacion_final_test.ipynb'] + [Path(p) for p in sources]
    for path in inputs:
        _canonical(path)
        if not path.is_file():
            raise ValueError('Missing inventory input')
        files['input/' + str(path)] = _sha(path)
    return files


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode('utf8')).hexdigest()


def _read_json(path):
    _canonical(path)
    with path.open(encoding='utf8') as stream:
        return json.load(stream)


def _project_provenance(protocol, context, result, fit_bundle):
    """Validate the complete identities before adapting copies for legacy checks."""
    full = context['provenance']
    expected = {'source': protocol['data']['source_sha256'],
                'index': protocol['data']['split_index_sha256']}
    if (not isinstance(full, dict) or full != result['dataset_identity'] or
            full != fit_bundle['provenance'] or
            any(full.get(key) != value for key, value in expected.items())):
        raise ValueError('Full provenance or protocol identity mismatch')
    context_copy = context.copy()
    result_copy = deepcopy(result)
    bundle_copy = deepcopy(fit_bundle)
    context_copy['provenance'] = expected.copy()
    result_copy['dataset_identity'] = expected.copy()
    bundle_copy['provenance'] = expected.copy()
    return context_copy, result_copy, bundle_copy


def recover_saved_evaluation(root, evaluation_id):
    """Verify saved evidence only; never change or complete the original transaction."""
    root = Path(root).resolve()
    if not isinstance(evaluation_id, str) or not re.fullmatch(r'[0-9a-f]{32}', evaluation_id):
        raise ValueError('Invalid evaluation identity')
    run = _canonical(root / 'artifacts/final_test/runs' / evaluation_id)
    if not run.is_dir():
        raise ValueError('Missing evaluation directory')
    manifest = _read_json(run / 'execution_manifest.json')
    sources = manifest['source_sha256']
    if not isinstance(sources, dict) or len(sources) != 79:
        raise ValueError('Expected exactly 79 frozen sources')
    before = _inventory(root, sources)
    try:
        if _read_json(run / 'execution_manifest.json') != manifest:
            raise ValueError('Manifest changed before inventory')
        receipt_path = root / 'artifacts/final_test/holdout_receipt.json'
        receipt = _read_json(receipt_path)
        protocol = resolve_protocol(root)
        digest = protocol_digest(protocol)
        result = _read_json(run / 'result.json')
        bundle = _read_json(run / 'fit_bundle.json')
        models = protocol['models']
        ids = [m['config_id'] for m in models]
        if (ids != ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003'] or
                [m['role'] for m in models] != ['primary', 'secondary', 'secondary'] or
                receipt.get('status') != 'failed_after_test' or receipt.get('test_consumed') is not True or
                receipt.get('evaluation_id') != evaluation_id or receipt.get('protocol') != protocol or
                receipt.get('protocol_digest') != digest or _read_json(run / 'protocol.json') != protocol or
                manifest.get('evaluation_id') != evaluation_id or manifest.get('protocol_sha256') != digest or
                result.get('evaluation_id') != evaluation_id or result.get('protocol_digest') != digest or
                manifest.get('data_identity') != protocol['data'] or
                manifest.get('roles') != {m['config_id']: m['role'] for m in models} or
                manifest.get('selected_cv_evidence') != {m['config_id']: m['selection_evidence'] for m in models} or
                manifest.get('prediction_rule') != protocol['prediction_rule'] or
                not isinstance(manifest.get('versions'), dict) or not manifest['versions']):
            raise ValueError('Receipt, protocol or manifest mismatch')
        for key in ('models', 'predictions', 'results'):
            ReceiptStore._paths(receipt[key], receipt)
        expected_models = {key: bundle['models'][key]['model_path'] for key in ids}
        if (receipt['models'] != expected_models or receipt['predictions'] != result['paths']['predictions'] or
                receipt['results'] != result['paths']['results'] or
                result['paths']['result'] != (run / 'result.json').relative_to(root).as_posix()):
            raise ValueError('Receipt evidence path mismatch')
        for group in (receipt['models'], receipt['predictions'], receipt['results']):
            for value in group.values():
                _canonical(root / value)
        verify_sources(sources)
        notebook_hash = notebook_digest(_read_json(root / '06_evaluacion_final_test.ipynb'))
        if notebook_hash != manifest['notebook_digest']:
            raise ValueError('Notebook functional digest changed')
        context = load_current_inputs(root)
        projected_context, projected_result, projected_bundle = _project_provenance(protocol, context, result, bundle)
        with _canonical(run / 'confusion.csv').open(newline='', encoding='utf8') as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != ['config_id', 'role', 'tn', 'fp', 'fn', 'tp']:
                raise ValueError('Confusion CSV columns mismatch')
            rows = list(reader)
        try:
            matrices = [{**{'config_id': row['config_id'], 'role': row['role']},
                         **{k: int(row[k]) for k in ('tn', 'fp', 'fn', 'tp')}} for row in rows]
        except (ValueError, TypeError, KeyError):
            raise ValueError('Malformed confusion CSV') from None
        if len(matrices) != 3 or {r['config_id'] for r in matrices} != set(ids) or \
                {r['config_id']: r for r in matrices} != {r['config_id']: r for r in result['confusion']}:
            raise ValueError('Confusion CSV mismatch')
        predictions = verify_predictions(root, protocol, projected_result, projected_context)
        tracking = verify_models_tracking(root, protocol, projected_result, projected_bundle, projected_context)
        if predictions['confusion'] != {r['config_id']: r for r in matrices} or \
                tracking['model_count'] != 3 or tracking['run_count'] != 3:
            raise ValueError('Component evidence mismatch')
        verify_sources(sources)
        if notebook_digest(_read_json(root / '06_evaluacion_final_test.ipynb')) != notebook_hash:
            raise ValueError('Notebook functional digest changed')
        proof = {'schema': 'creditcardfraud.final-test-recovery/v1',
                 'status': 'recovered_evidence_verified', 'evaluation_id': evaluation_id,
                 'original_transaction_status': 'failed_after_test', 'test_consumed': True,
                 'read_only': True, 'receipt_modified': False, 'no_refit': True, 'no_reprediction': True,
                 'original_receipt_sha256': _sha(receipt_path),
                 'manifest_sha256': _sha(run / 'execution_manifest.json'),
                 'result_sha256': _sha(run / 'result.json'), 'fit_bundle_sha256': _sha(run / 'fit_bundle.json'),
                 'protocol_sha256': digest, 'source_count': len(sources), 'source_sha256': sources,
                 'notebook_digest': notebook_hash,
                 'full_provenance': context['provenance'], 'full_provenance_sha256': _digest(context['provenance']),
                 'projection': {'fields': ['source', 'index'], 'reason': 'Legacy checkers require exactly two identity keys; full identities were compared first.'},
                 'prediction_check': predictions, 'model_tracking_check': tracking,
                 'model_count': 3, 'run_count': 3, 'auditor_sha256': _sha(Path(__file__).resolve())}
        json.dumps(proof, allow_nan=False)
    finally:
        if _inventory(root, sources) != before:
            raise ValueError('Original input inventory changed during audit')
    proof['original_inventory'] = {'match': True, 'file_count': len(before), 'sha256': _digest(before)}
    json.dumps(proof, allow_nan=False)
    return proof


def main(argv=None, root=None):
    parser = argparse.ArgumentParser(description='Audit saved final-test evidence without inference.')
    parser.add_argument('--evaluation-id', required=True)
    parser.add_argument('--write-proof', action='store_true')
    args = parser.parse_args(argv)
    root = Path(root if root is not None else Path(__file__).resolve().parents[1]).resolve()
    proof = recover_saved_evaluation(root, args.evaluation_id)
    if not args.write_proof:
        print(json.dumps(proof, ensure_ascii=False, allow_nan=False, sort_keys=True))
        return
    parent = root / 'artifacts/final_test/recovery' / args.evaluation_id
    _canonical(parent)
    parent.mkdir(parents=True, exist_ok=True)
    _canonical(parent)
    directory = parent / uuid.uuid4().hex
    directory.mkdir(exist_ok=False)
    path = directory / 'audit.json'
    with path.open('x', encoding='utf8') as stream:
        json.dump(proof, stream, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
    print(json.dumps({'status': proof['status'], 'evaluation_id': args.evaluation_id,
                      'original_transaction_status': proof['original_transaction_status'],
                      'proof_path': path.relative_to(root).as_posix()}, allow_nan=False))


if __name__ == '__main__':
    main()
