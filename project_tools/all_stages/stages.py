"""Explicit, invocation-owned adapters for the existing training engines."""

import importlib
import csv
import hashlib
import json
import math
import re
import sys
import uuid
from pathlib import Path


def _training_engine(root):
    # The original engine imports sibling modules by their top-level names.
    scripts = str(root / 'scripts')
    inserted = scripts not in sys.path
    if inserted:
        sys.path.insert(0, scripts)
    try:
        return importlib.import_module('scripts.train_comparison')
    finally:
        if inserted:
            sys.path.remove(scripts)


def load_current_inputs(root):
    """Load and validate current project inputs without fitting a model."""
    root = Path(root).resolve()
    data, indices, configurations, provenance = _training_engine(root).load_inputs(
        root.parent / 'creditcard.csv',
        root / 'artifacts/splits/academic_indices.csv',
        root / 'artifacts/splits/academic_manifest.json',
        root / 'artifacts/preparation/preparation_manifest.json',
        root / 'configs/training.json',
    )
    return {'root': root, 'data': data, 'indices': indices,
            'configurations': configurations, 'provenance': provenance}


def run_stage001(root, paths, context=None, progress_callback=None):
    """Run the original comparison privately; an external audit is still required."""
    root = Path(root).resolve()
    if paths.full_pipeline_root != (root / 'artifacts/full_pipeline').resolve():
        raise ValueError('Invocation is not owned by the project')
    if context is None:
        context = load_current_inputs(root)
    if Path(context['root']).resolve() != root:
        raise ValueError('Input context belongs to another project')
    configs = context['configurations']
    if len(configs) != 9:
        raise ValueError('Expected nine original configurations')
    options = {'training_root': paths.stage_root('001'), 'configurations': configs,
               'provenance': context['provenance'], 'publish_latest': False}
    if progress_callback is not None:
        options['progress_callback'] = progress_callback
    result = _training_engine(root).run_comparison(context['data'], context['indices'], **options)
    manifest = result['manifest']
    batch = paths.validate_batch('001', manifest['batch_id'], result['batch_dir'])
    tracker = result['tracking']
    paths.validate_tracker(tracker)
    if (Path(manifest['batch_dir']).resolve() != batch or
            manifest['configurations'] != configs or
            manifest['provenance'] != context['provenance'] or
            manifest['run_ids'] != result['run_ids'] or
            manifest['tracking_uri'] != tracker.uri or result['tracking_uri'] != tracker.uri or
            manifest['artifact_root'] != Path(tracker.artifact_root).as_uri()):
        raise ValueError('Native result does not match its invocation context')
    runs = result['run_ids']
    if set(runs) != set(configs):
        raise ValueError('Run configurations differ from original configurations')
    ids = []
    for run in runs.values():
        if len(run['children']) != 5:
            raise ValueError('Expected five child runs per configuration')
        ids.extend([run['parent'], *run['children']])
    if (len(ids) != 54 or len(set(ids)) != 54 or
            any(not isinstance(item, str) or not re.fullmatch(r'[0-9a-f]{32}', item) for item in ids)):
        raise ValueError('Invalid or repeated run IDs')
    manifest_path = batch / 'manifest.json'
    comparison_path = batch / 'comparison.csv'
    if (not comparison_path.is_file() or
            json.loads(manifest_path.read_text(encoding='utf-8')) != manifest):
        raise ValueError('Saved native artifacts do not match the result')
    return {'stage': '001', 'invocation_id': paths.invocation_id,
            'batch_id': manifest['batch_id'], 'batch_dir': batch,
            'manifest': manifest, 'manifest_path': manifest_path,
            'comparison_path': comparison_path, 'run_ids': runs,
            'tracking_uri': tracker.uri, 'tracking': tracker,
            'context': context, 'native_result': result,
            'audit_status': 'saved_pending_audit'}


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _verify_runs(runs, configs):
    if set(runs) != set(configs):
        raise ValueError('Run configuration identities differ')
    ids = []
    for run in runs.values():
        if len(run['children']) != 5:
            raise ValueError('Expected five child runs per configuration')
        ids.extend([run['parent'], *run['children']])
    if (len(ids) != len(set(ids)) or
            any(not isinstance(i, str) or not re.fullmatch(r'[0-9a-f]{32}', i) for i in ids)):
        raise ValueError('Invalid or repeated run IDs')
    return set(ids)


def _bound_stage(root, paths, result, stage):
    if (paths.full_pipeline_root != (root / 'artifacts/full_pipeline').resolve() or
            result['stage'] != stage or result['invocation_id'] != paths.invocation_id):
        raise ValueError('Stage belongs to another invocation')
    batch = paths.validate_batch(stage, result['batch_id'], result['batch_dir'])
    tracker = result['tracking']
    paths.validate_tracker(tracker)
    manifest = result['manifest']
    if (manifest['batch_id'] != result['batch_id'] or
            Path(manifest['batch_dir']).resolve() != batch or
            result['tracking_uri'] != tracker.uri or manifest['tracking_uri'] != tracker.uri or
            manifest['run_ids'] != result['run_ids'] or
            json.loads((batch / 'manifest.json').read_text(encoding='utf-8')) != manifest):
        raise ValueError('Stage manifest is stale or inconsistent')
    _verify_runs(result['run_ids'], manifest['configurations'])
    return batch, manifest, tracker


def _input_snapshot(root, context, extra):
    input_paths = {'source': root.parent / 'creditcard.csv',
                   'index': root / 'artifacts/splits/academic_indices.csv',
                   'split_manifest': root / 'artifacts/splits/academic_manifest.json',
                   'preparation_manifest': root / 'artifacts/preparation/preparation_manifest.json',
                   'config': root / 'configs/training.json'}
    provenance = context['provenance']
    for key, path in input_paths.items():
        if _hash(path) != provenance[key]:
            raise ValueError(f'Current {key} fingerprint differs from Stage 001')
    for key, value in provenance.items():
        if key.startswith('scripts/') and _hash(root / key) != value:
            raise ValueError('Current helper fingerprint differs from Stage 001')
    paths = list(input_paths.values()) + list(extra)
    paths += [root / key for key in provenance if key.startswith('scripts/')]
    paths += list((root / 'scripts').glob('*.py'))
    paths += list((root / 'rf_xgb_adjustments').rglob('*.py'))
    paths += list((root / 'rf_xgb_adjustments').glob('*.json'))
    paths += list((root / 'stage3_comparison').rglob('*.py'))
    paths += list((root / 'project_tools/all_stages').glob('*.py'))
    paths += [root / '04_entrenamiento_comparacion.ipynb', root / 'requirements.txt']
    if any(not path.is_file() for path in paths):
        raise ValueError('A required source snapshot file is missing')
    return {str(path.resolve()): _hash(path) for path in sorted(set(paths))}


def run_stage002(root, paths, stage001_result, progress_callback=None):
    """Run native adjustments against fresh Stage 001 references and its tracker."""
    root = Path(root).resolve()
    batch, original, tracker = _bound_stage(root, paths, stage001_result, '001')
    context = stage001_result['context']
    if (Path(context['root']).resolve() != root or
            original['configurations'] != context['configurations'] or
            original['provenance'] != context['provenance']):
        raise ValueError('Original context no longer matches Stage 001')
    production = importlib.import_module('rf_xgb_adjustments.production')
    pandas = importlib.import_module('pandas')
    references = {key: str(batch / f'{key}_oof.csv') for key in ('random_forest_001', 'xgboost_001')}
    dev = context['indices'].loc[context['indices'].partition == 'development', ['row_index', 'validation_fold']]
    truth = context['data'].loc[dev.row_index, 'Class']
    for path in references.values():
        production.validate_oof(pandas.read_csv(path), dev, truth)
    snapshot = _input_snapshot(root, context, [batch / 'manifest.json', *map(Path, references.values())])
    configurations = production.resolve_configurations(context['configurations'])
    bundle = {'root': str(root), 'data': context['data'], 'indices': context['indices'],
              'source_batch_id': original['batch_id'], 'configurations': configurations,
              'references': references, 'provenance': context['provenance'],
              'source_snapshot': snapshot, 'reference_runs': {key: original['run_ids'][key] for key in references},
              'versions': original['versions']}
    options = {'output_root': paths.stage_root('002'), 'tracker': tracker, 'publish_latest': False}
    if progress_callback is not None:
        options['progress_callback'] = progress_callback
    manifest = production.run_adjustments(bundle, **options)
    new_batch = paths.validate_batch('002', manifest['batch_id'], manifest['batch_dir'])
    if (manifest['source_batch_id'] != original['batch_id'] or manifest['configurations'] != configurations or
            manifest['reference_runs'] != bundle['reference_runs'] or manifest['source_snapshot'] != snapshot or
            manifest['provenance'] != context['provenance'] or manifest['tracking_uri'] != tracker.uri or
            json.loads((new_batch / 'manifest.json').read_text(encoding='utf-8')) != manifest or
            not (new_batch / 'comparison.csv').is_file()):
        raise ValueError('Adjustment manifest differs from its fresh inputs')
    if _verify_runs(manifest['run_ids'], configurations) & _verify_runs(original['run_ids'], original['configurations']):
        raise ValueError('Adjustment runs overlap original runs')
    return {'stage': '002', 'invocation_id': paths.invocation_id, 'batch_id': manifest['batch_id'],
            'batch_dir': new_batch, 'manifest': manifest, 'manifest_path': new_batch / 'manifest.json',
            'comparison_path': new_batch / 'comparison.csv', 'run_ids': manifest['run_ids'],
            'tracking_uri': tracker.uri, 'tracking': tracker, 'context': context, 'bundle': bundle,
            'display_config_ids': {name: name.removesuffix('_001') + '_002' for name in configurations},
            'audit_status': 'saved_pending_audit'}


def run_stage003(root, paths, stage001_result, stage002_result, progress_callback=None):
    """Record the seven declared variants using only the two fresh batches."""
    root = Path(root).resolve()
    batch1, first, tracker = _bound_stage(root, paths, stage001_result, '001')
    batch2, second, tracker2 = _bound_stage(root, paths, stage002_result, '002')
    context = stage001_result['context']
    if (tracker2 is not tracker or stage002_result['context'] is not context or
            Path(context['root']).resolve() != root or first['configurations'] != context['configurations'] or
            first['provenance'] != context['provenance'] or second['source_batch_id'] != first['batch_id']):
        raise ValueError('Stages do not share the same fresh context and tracker')
    production = importlib.import_module('rf_xgb_adjustments.production')
    registry = importlib.import_module('stage3_comparison.registry')
    tracking = importlib.import_module('stage3_comparison.tracking')
    if second['configurations'] != production.resolve_configurations(first['configurations']):
        raise ValueError('Adjustment parameters differ from the fresh original')
    if second['reference_runs'] != {key: first['run_ids'][key] for key in ('random_forest_001', 'xgboost_001')}:
        raise ValueError('Adjustment references are stale')
    bundle = stage002_result['bundle']
    expected_refs = {key: str(batch1 / f'{key}_oof.csv') for key in ('random_forest_001', 'xgboost_001')}
    required_snapshot = {str((batch1 / 'manifest.json').resolve()),
                         *[str(Path(path).resolve()) for path in expected_refs.values()]}
    if (bundle['references'] != expected_refs or bundle['source_batch_id'] != first['batch_id'] or
            bundle['reference_runs'] != second['reference_runs'] or
            bundle['versions'] != first['versions'] or second['provenance'] != context['provenance'] or
            second['source_snapshot'] != bundle['source_snapshot'] or
            not required_snapshot.issubset(second['source_snapshot'])):
        raise ValueError('Adjustment source binding is incomplete or stale')
    if _verify_runs(first['run_ids'], first['configurations']) & _verify_runs(second['run_ids'], second['configurations']):
        raise ValueError('Previous stages share run IDs')
    for path, expected in second['source_snapshot'].items():
        if _hash(path) != expected:
            raise ValueError('Adjustment source snapshot changed')
    configs = registry.resolve_configurations(root)
    if set(configs) != set(registry.DECLARATIONS) or len(configs) != 7:
        raise ValueError('Unexpected Stage 003 declarations')
    references = {}
    for name, config in configs.items():
        reference, parameter, replacement = registry.DECLARATIONS[name]
        is_adjustment = reference == 'xgb_300_lr005_001'
        source_manifest, source_batch = (second, batch2) if is_adjustment else (first, batch1)
        base = source_manifest['configurations'][reference]
        expected = dict(base['params'])
        if parameter not in expected or expected[parameter] == replacement:
            raise ValueError('Invalid declared parameter change')
        expected[parameter] = replacement
        if (config['reference'] != reference or config['source'] != (base['source_config_id'] if is_adjustment else reference)
                or config['algorithm'] != base['algorithm'] or config['params'] != expected):
            raise ValueError('Stage 003 differs from its fresh reference')
        oof = source_batch / f'{reference}_oof.csv'
        if not oof.is_file():
            raise ValueError('Reference OOF is missing')
        if is_adjustment and second['artifact_sha256'].get(oof.name) != _hash(oof):
            raise ValueError('Adjustment reference OOF changed')
        references[name] = {'config_id': reference, 'batch_id': source_manifest['batch_id'],
                            'run_ids': source_manifest['run_ids'][reference],
                            'oof_path': str(oof), 'oof_sha256': _hash(oof)}
    snapshot = _input_snapshot(root, context, [batch1 / 'manifest.json', batch2 / 'manifest.json',
                                               *[Path(ref['oof_path']) for ref in references.values()],
                                               root / 'rf_xgb_adjustments/configurations.json'])
    batch_id = uuid.uuid4().hex
    batch = paths.validate_batch('003', batch_id, paths.stage_root('003') / 'batches' / batch_id)
    batch.mkdir(parents=True, exist_ok=False)
    rows, runs, artifacts = [], {}, {}
    from project_tools.reproduction.progress import configuration
    for index, (name, config) in enumerate(configs.items(), 1):
        with configuration(progress_callback, name, config['algorithm'], index, len(configs)):
            ref = references[name]
            metadata = {'source_batch_id': first['batch_id'], 'reference_batch_id': ref['batch_id'],
                        'reference_parent_run_id': ref['run_ids']['parent'], 'reference_runs': ref['run_ids'],
                        'provenance': context['provenance'], 'versions': first['versions']}
            result = tracking.record_configuration(context['data'], context['indices'], name, config,
                                                   batch, tracker, metadata)
            runs[name] = result['runs']
            for metric in ('accuracy', 'precision', 'recall', 'f1'):
                for suffix in ('mean', 'std'):
                    value = result['summary'][f'cv_{metric}_{suffix}']
                    if not math.isfinite(value):
                        raise ValueError('Stage 003 metric is not finite')
            rows.append({'config_id': name, 'algorithm': config['algorithm'], **result['summary']})
            expected_files = [batch / f'{name}_oof.csv', batch / f'{name}_folds.csv',
                              batch / f'{name}_oof_confusion.png']
            for fold in range(5):
                fold_dir = batch / name / f'fold_{fold}'
                expected_files.extend(fold_dir / filename for filename in
                                      ('pipeline.pkl', 'fold_evidence.json', 'confusion_matrix.png'))
            for path in expected_files:
                if not path.is_file() or not path.resolve().is_relative_to(batch):
                    raise ValueError('Missing or foreign Stage 003 artifact')
                artifacts[str(path.relative_to(batch))] = _hash(path)
    new_ids = _verify_runs(runs, configs)
    if new_ids & (_verify_runs(first['run_ids'], first['configurations']) |
                  _verify_runs(second['run_ids'], second['configurations'])):
        raise ValueError('Stage 003 run IDs overlap preceding stages')
    comparison = batch / 'comparison.csv'
    with comparison.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    artifacts['comparison.csv'] = _hash(comparison)
    if any(_hash(path) != expected for path, expected in snapshot.items()):
        raise ValueError('Source snapshot changed during Stage 003')
    manifest = {'batch_id': batch_id, 'batch_dir': str(batch), 'configurations': configs,
                'run_ids': runs, 'tracking_uri': tracker.uri, 'experiment_id': tracker.experiment_id,
                'source_batch_id': first['batch_id'], 'reference_bindings': references,
                'provenance': context['provenance'], 'versions': first['versions'],
                'source_snapshot': snapshot, 'artifact_sha256': artifacts}
    manifest_path = batch / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return {'stage': '003', 'invocation_id': paths.invocation_id, 'batch_id': batch_id,
            'batch_dir': batch, 'manifest': manifest, 'manifest_path': manifest_path,
            'comparison_path': comparison, 'run_ids': runs, 'tracking_uri': tracker.uri,
            'tracking': tracker, 'context': context, 'audit_status': 'saved_pending_audit'}
