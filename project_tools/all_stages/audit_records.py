"""Compose the invocation-owned, read-only stage evidence audits."""
import hashlib
import json
from pathlib import Path

from .audit_metrics import validate_metrics
from .audit_tracking import validate_tracking
from .audit_models import validate_models
from .fingerprints import verify_sources


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _lineage(root, paths, result):
    stage, manifest = result['stage'], result['manifest']
    if stage == '001':
        return
    snapshot = manifest['source_snapshot']
    verify_sources(snapshot)
    first_id = manifest['source_batch_id']
    first_batch = paths.validate_batch('001', first_id, paths.stage_root('001') / 'batches' / first_id)
    first_path = first_batch / 'manifest.json'
    _require(str(first_path) in snapshot, 'Missing first manifest fingerprint')
    first = json.loads(first_path.read_text(encoding='utf-8'))
    _require(first['batch_id'] == first_id, 'First batch identity mismatch')
    if stage == '002':
        from rf_xgb_adjustments.production import resolve_configurations
        bundle = result['bundle']
        names = ('random_forest_001', 'xgboost_001')
        references = {name: str(first_batch / f'{name}_oof.csv') for name in names}
        runs = {name: first['run_ids'][name] for name in names}
        _require(bundle['references'] == references and bundle['source_batch_id'] == first_id
                 and bundle['reference_runs'] == runs == manifest['reference_runs']
                 and bundle['source_snapshot'] == snapshot
                 and bundle['configurations'] == manifest['configurations']
                 and manifest['configurations'] == resolve_configurations(first['configurations'])
                 and all(path in snapshot for path in references.values()), 'Adjustment lineage mismatch')
        return
    from stage3_comparison.registry import DECLARATIONS
    bindings, configs = manifest['reference_bindings'], manifest['configurations']
    _require(set(bindings) == set(configs) == set(DECLARATIONS), 'Variant bindings mismatch')
    for name, (reference, parameter, replacement) in DECLARATIONS.items():
        ref = bindings[name]
        source_stage = '002' if reference == 'xgb_300_lr005_001' else '001'
        source_id = ref['batch_id']
        source_batch = paths.validate_batch(source_stage, source_id, paths.stage_root(source_stage) / 'batches' / source_id)
        source_path = source_batch / 'manifest.json'
        oof = source_batch / f'{reference}_oof.csv'
        _require(str(source_path) in snapshot and str(oof) in snapshot, 'Missing reference fingerprint')
        source = json.loads(source_path.read_text(encoding='utf-8'))
        _require(source['batch_id'] == source_id and (source_stage != '001' or source_id == first_id)
                 and (source_stage != '002' or source['source_batch_id'] == first_id)
                 and ref['config_id'] == reference and ref['run_ids'] == source['run_ids'][reference]
                 and ref['oof_path'] == str(oof) and ref['oof_sha256'] == _hash(oof), 'Reference mismatch')
        base, config = source['configurations'][reference], configs[name]
        expected = dict(base['params'])
        _require(parameter in expected and expected[parameter] != replacement, 'Invalid variant declaration')
        expected[parameter] = replacement
        _require(config['params'] == expected and config['algorithm'] == base['algorithm']
                 and config['reference'] == reference
                 and config['source'] == (base['source_config_id'] if source_stage == '002' else reference),
                 'Variant parameter lineage mismatch')


def audit_stage_records(root, paths, stage_result, previous_snapshot=None):
    """Validate one saved stage and return JSON-safe proof for the coordinator."""
    _require(isinstance(stage_result, dict) and stage_result.get('stage') in ('001', '002', '003'),
             'Invalid stage envelope')
    root = Path(root).resolve()
    stage = stage_result['stage']
    _require(paths.full_pipeline_root == (root / 'artifacts/full_pipeline').resolve()
             and stage_result['invocation_id'] == paths.invocation_id, 'Invocation mismatch')
    source = stage_result['context'].get('invocation_source_sha256')
    verify_sources(source)
    batch = paths.validate_batch(stage, stage_result['batch_id'], stage_result['batch_dir'])
    tracker = stage_result['tracking']
    paths.validate_tracker(tracker)
    manifest = stage_result['manifest']
    manifest_path = batch / 'manifest.json'
    _require(Path(stage_result['manifest_path']).resolve() == manifest_path
             and manifest['batch_id'] == stage_result['batch_id']
             and Path(manifest['batch_dir']).resolve() == batch
             and manifest['tracking_uri'] == stage_result['tracking_uri'] == tracker.uri
             and manifest['run_ids'] == stage_result['run_ids'], 'Manifest binding mismatch')
    def check_manifest():
        canonical = lambda value: json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)
        _require(canonical(json.loads(manifest_path.read_text(encoding='utf-8'))) == canonical(manifest),
                 'Manifest changed')
        return _hash(manifest_path)
    manifest_hash = check_manifest()
    _lineage(root, paths, stage_result)
    metrics = validate_metrics(stage_result)
    tracking = validate_tracking(paths, stage_result, metrics, previous_snapshot)
    models = validate_models(stage_result, metrics)
    _require(check_manifest() == manifest_hash, 'Manifest bytes changed')
    _lineage(root, paths, stage_result)
    verify_sources(source)
    proof = {'stage': stage, 'invocation_id': paths.invocation_id, 'batch_id': stage_result['batch_id'],
             'manifest_sha256': manifest_hash, 'rows': metrics['rows'], **tracking, **models}
    json.dumps(proof, allow_nan=False)
    return proof
