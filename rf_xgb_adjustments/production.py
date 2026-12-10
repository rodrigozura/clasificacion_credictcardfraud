"""Validated inputs, six-configuration CV batch and read-only audit."""
import hashlib
import json
import os
import re
import sys
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from .configurations import PREDECLARED, resolve_configurations
from .training import FEATURES, METRICS, build_pipeline, score_predictions, validate_oof
from .tracking import record_configuration

REFERENCE_COLUMNS = ('row_index', 'fold', 'y_true', 'y_pred')


def assert_reference_identity(actual, reference):
    """Compare every development-row identity and prediction, independent of order."""
    for frame in (actual, reference):
        if not set(REFERENCE_COLUMNS).issubset(frame.columns):
            raise ValueError('Reference identity columns are missing')
        if frame.loc[:, list(REFERENCE_COLUMNS)].isna().any().any():
            raise ValueError('Reference identity contains missing values')
        if frame.row_index.duplicated().any():
            raise ValueError('Reference identity contains duplicate rows')
        if not frame.y_true.isin([0, 1]).all() or not frame.y_pred.isin([0, 1]).all():
            raise ValueError('Reference labels must be binary')
    left = actual.loc[:, list(REFERENCE_COLUMNS)].sort_values('row_index').reset_index(drop=True)
    right = reference.loc[:, list(REFERENCE_COLUMNS)].sort_values('row_index').reset_index(drop=True)
    if not np.array_equal(left.to_numpy(), right.to_numpy()):
        raise ValueError('Reference OOF identity mismatch')


def _hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _snapshot(paths):
    return {str(Path(path).resolve()): _hash(path) for path in sorted(set(paths)) if Path(path).is_file()}


def load_production_inputs(root=None, source_batch_id=None):
    """Load validated original inputs and the selected reference batch without fitting."""
    root = Path(root or Path(__file__).resolve().parents[1]).resolve()
    pointer_path = root / 'artifacts/training/latest_comparison.json'
    try:
        pointer = json.loads(pointer_path.read_text(encoding='utf-8')) if source_batch_id is None else None
        selected = pointer['batch_id'] if pointer is not None else source_batch_id
        if not isinstance(selected, str) or not re.fullmatch(r'[0-9a-f]{32}', selected):
            raise ValueError('Invalid source batch ID')
        baseline = root / 'artifacts/training/batches' / selected
        manifest_path = baseline / 'manifest.json'
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old['batch_id'] != selected or (pointer is not None and pointer != old):
            raise ValueError('Source pointer and manifest differ')
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError('Invalid or missing original comparison; run original comparison first') from exc
    scripts = root / 'scripts'
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from train_comparison import load_inputs

    # Valida huellas y referencias; configurations.py copia parámetros y aplica diferencias.
    inputs = [root.parent / 'creditcard.csv', root / 'artifacts/splits/academic_indices.csv',
              root / 'artifacts/splits/academic_manifest.json',
              root / 'artifacts/preparation/preparation_manifest.json', root / 'configs/training.json']
    data, indices, original, provenance = load_inputs(*inputs)
    if old['configurations'] != original:
        raise ValueError('Unexpected source configurations; run original comparison first')
    if any(old['provenance'].get(key) != value for key, value in provenance.items()):
        raise ValueError('Source batch provenance differs from current inputs; run original comparison first')
    references = {family: str(baseline / f'{family}_oof.csv')
                  for family in ('random_forest_001', 'xgboost_001')}
    try:
        run_ids = [old['run_ids'][key] for key in references]
        ids = [run_id for run in run_ids for run_id in [run['parent'], *run['children']]]
        if (any(len(run['children']) != 5 for run in run_ids)
                or len(ids) != len(set(ids))
                or any(not isinstance(item, str) or not re.fullmatch(r'[0-9a-f]{32}', item) for item in ids)
                or any(not Path(path).is_file() for path in references.values())):
            raise ValueError('Missing or invalid reference evidence')
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('Invalid source references; run original comparison first') from exc
    # El puntero selecciona el lote; la evidencia inmutable es su manifiesto y OOF.
    paths = inputs + [manifest_path, *(Path(p) for p in references.values()),
                      root / '04_entrenamiento_comparacion.ipynb', root / 'requirements.txt']
    paths += list(scripts.glob('*.py')) + list((root / 'rf_xgb_adjustments').rglob('*.py'))
    paths += list((root / 'rf_xgb_adjustments').glob('*.json'))
    return {'root': str(root), 'data': data, 'indices': indices, 'source_batch_id': selected,
            'configurations': resolve_configurations(original), 'references': references,
            'provenance': provenance, 'source_snapshot': _snapshot(paths),
            'reference_runs': {key: old['run_ids'][key] for key in references}, 'versions': old['versions']}


def _source_check(bundle):
    # La identidad es por bytes: añadir comentarios invalida huellas históricas.
    expected = bundle['source_snapshot']
    if _snapshot([Path(path) for path in expected]) != expected:
        raise ValueError('Source snapshot changed')


def _batch_hashes(directory):
    return {str(path.relative_to(directory)): _hash(path) for path in sorted(directory.rglob('*'))
            if path.is_file() and path.name != 'manifest.json'}


def run_adjustments(bundle, output_root=None, tracker=None, publish_latest=False, progress_callback=None):
    """Train six resolved configurations; publication is opt-in and audited."""
    _source_check(bundle)
    configs = bundle['configurations']
    if set(configs) != set(PREDECLARED):
        raise ValueError('Expected exactly six predeclared configurations')
    for name, (source, overrides) in PREDECLARED.items():
        config = configs[name]
        if (config['source_config_id'] != source or config['overrides'] != overrides
                or config['algorithm'] != ('random_forest' if source.startswith('random_forest') else 'xgboost')):
            raise ValueError('Invalid configuration lineage')
        if any(config['params'].get(key) != value for key, value in overrides.items()):
            raise ValueError('Invalid configuration overrides')
        base = configs['rf_original_001' if source.startswith('random_forest') else 'xgb_original_001']
        if config['params'] != {**base['params'], **overrides}:
            raise ValueError('Configuration differs from its family reference')
    root = Path(bundle.get('root', Path(__file__).resolve().parents[1]))
    output_root = Path(output_root or root / 'artifacts/rf_xgb_adjustments').resolve()
    if tracker is None:
        from scripts.mlflow_tracking import LocalTracking
        tracker = LocalTracking(root / 'artifacts/training/mlflow')
    batch_id = uuid.uuid4().hex
    batch = output_root / 'batches' / batch_id
    batch.mkdir(parents=True, exist_ok=False)
    metadata = {'provenance': bundle['provenance'], 'versions': bundle['versions'], 'features': FEATURES,
                'source_batch_id': bundle['source_batch_id'], 'reference_runs': bundle['reference_runs'],
                'test_fitted_transformed_or_predicted': False, 'std_ddof': 0}
    rows, runs = [], {}
    # Entrena las seis variantes, incluidos ambos originales reentrenados como controles.
    from project_tools.reproduction.progress import configuration
    for index, (name, config) in enumerate(configs.items(), 1):
        with configuration(progress_callback, name, config['algorithm'], index, len(configs)):
            result = record_configuration(bundle['data'], bundle['indices'], name, config, batch, tracker, {}, metadata)
            if name in ('rf_original_001', 'xgb_original_001'):
                assert_reference_identity(result['oof'], pd.read_csv(bundle['references'][config['source_config_id']]))
            rows.append({'config_id': name, 'algorithm': config['algorithm'], **result['summary']})
            runs[name] = result['runs']
    # Las diferencias son frente a la referencia de cada familia, no una selección final.
    comparison = pd.DataFrame(rows).set_index('config_id')
    for name, config in configs.items():
        reference = 'rf_original_001' if config['algorithm'] == 'random_forest' else 'xgb_original_001'
        for metric in METRICS:
            comparison.loc[name, f'delta_{metric}'] = (comparison.loc[name, f'cv_{metric}_mean'] -
                                                        comparison.loc[reference, f'cv_{metric}_mean'])
    comparison.to_csv(batch / 'comparison.csv')
    (batch / 'metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    _source_check(bundle)
    manifest = {'batch_id': batch_id, 'batch_dir': str(batch), 'run_ids': runs,
                 'configurations': configs, 'source_batch_id': bundle['source_batch_id'],
                'source_snapshot': bundle['source_snapshot'], 'provenance': bundle['provenance'],
                'reference_runs': bundle['reference_runs'], 'tracking_uri': tracker.uri,
                'experiment_id': tracker.experiment_id, 'artifact_sha256': _batch_hashes(batch)}
    (batch / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    audit_saved_results(bundle, manifest, tracker.client)
    if publish_latest:
        publish_latest(bundle, manifest, tracker.client, output_root / 'latest_comparison.json')
    return manifest


def audit_saved_results(bundle, manifest, client):
    """Verify existing outputs and runs without fitting or creating a tracker."""
    # Auditoría de huellas, estados y artefactos existentes; no ajusta modelos.
    _source_check(bundle)
    batch = Path(manifest['batch_dir'])
    if (batch.name != manifest['batch_id'] or manifest['source_batch_id'] != bundle['source_batch_id'] or manifest['configurations'] != bundle['configurations']
            or manifest['source_snapshot'] != bundle['source_snapshot']
            or manifest['provenance'] != bundle['provenance']
            or manifest['reference_runs'] != bundle['reference_runs']
            or json.loads((batch / 'manifest.json').read_text(encoding='utf-8')) != manifest
            or _batch_hashes(batch) != manifest['artifact_sha256']):
        raise ValueError('Manifest or artifact fingerprints differ')
    if set(manifest['run_ids']) != set(PREDECLARED) or len(list(batch.glob('*/fold_*/pipeline.pkl'))) != 30:
        raise ValueError('Expected six configurations and 30 pipelines')
    comparison = pd.read_csv(batch / 'comparison.csv').set_index('config_id')
    indices, data = bundle['indices'], bundle['data']
    dev = indices.loc[indices.partition == 'development', ['row_index', 'validation_fold']]
    truth = data.loc[dev.row_index, 'Class']
    all_ids = []
    for name, config in bundle['configurations'].items():
        ids = manifest['run_ids'][name]
        all_ids += [ids['parent'], *ids['children']]
        if len(ids['children']) != 5:
            raise ValueError('Expected five child runs')
        params = {key: str(value) for key, value in build_pipeline(config).get_params(deep=True).items()
                  if key.startswith(('classifier__', 'scaler__'))}
        def check_run(run_id, role, fold=None):
            run = client.get_run(run_id)
            tags = {'role': role, 'batch_id': manifest['batch_id'], 'config_id': name,
                    'algorithm': config['algorithm'], 'stage': 'cv', 'comparison_scope': 'rf_xgb_adjustments',
                    'source_batch_id': bundle['source_batch_id'], 'source_config_id': config['source_config_id']}
            if fold is not None:
                tags.update({'fold': str(fold), 'mlflow.parentRunId': ids['parent']})
            if (run.info.status != 'FINISHED' or run.info.experiment_id != manifest['experiment_id']
                    or any(run.data.tags.get(key) != value for key, value in tags.items())
                    or any(run.data.params.get(key) != value for key, value in params.items())):
                raise ValueError('Invalid run status, tags or parameters')
            return run
        parent = check_run(ids['parent'], 'cv_summary')
        oof = pd.read_csv(batch / f'{name}_oof.csv')
        validate_oof(oof, dev, truth)
        if name in ('rf_original_001', 'xgb_original_001'):
            assert_reference_identity(oof, pd.read_csv(bundle['references'][config['source_config_id']]))
        folds = pd.read_csv(batch / f'{name}_folds.csv').set_index('fold')
        scores = []
        for fold, run_id in enumerate(ids['children']):
            child = check_run(run_id, 'cv_fold', fold)
            subset = oof[oof.fold == fold]
            score = score_predictions(subset.y_true, subset.y_pred)
            scores.append(score)
            evidence = json.loads(Path(client.download_artifacts(run_id, 'fold_evidence.json')).read_text(encoding='utf-8'))
            train = dev.loc[dev.validation_fold != fold, 'row_index'].to_numpy()
            if (evidence['child_run_id'] != run_id or evidence['training_rows_sha256'] != hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
                    or evidence['scaler_samples'] != len(train) or evidence['confusion_matrix'] != score['confusion_matrix']):
                raise ValueError('Fold evidence mismatch')
            for metric in METRICS:
                if not np.isclose(child.data.metrics[f'val_{metric}'], score[metric]) or not np.isclose(folds.loc[fold, metric], score[metric]):
                    raise ValueError('Fold score mismatch')
            for remote, local in [('model/pipeline.pkl', 'pipeline.pkl'), ('confusion_matrix.png', 'confusion_matrix.png'),
                                  ('model/requirements.json', 'requirements.json')]:
                if _hash(client.download_artifacts(run_id, remote)) != _hash(batch / name / f'fold_{fold}' / local):
                    raise ValueError('Logged artifact mismatch')
        for metric in METRICS:
            values = [score[metric] for score in scores]
            for suffix, value in [('mean', np.mean(values)), ('std', np.std(values, ddof=0))]:
                key = f'cv_{metric}_{suffix}'
                if not np.isclose(parent.data.metrics[key], value) or not np.isclose(comparison.loc[name, key], value):
                    raise ValueError('Aggregate metric mismatch')
            ref = 'rf_original_001' if config['algorithm'] == 'random_forest' else 'xgb_original_001'
            if not np.isclose(comparison.loc[name, f'delta_{metric}'], comparison.loc[name, f'cv_{metric}_mean'] - comparison.loc[ref, f'cv_{metric}_mean']):
                raise ValueError('Delta mismatch')
        pooled = score_predictions(oof.y_true, oof.y_pred)['confusion_matrix']
        logged = json.loads(Path(client.download_artifacts(ids['parent'], 'oof_score.json')).read_text(encoding='utf-8'))
        if logged['confusion_matrix'] != pooled:
            raise ValueError('Pooled confusion matrix mismatch')
        for artifact in (f'{name}_oof.csv', f'{name}_folds.csv', f'{name}_oof_confusion.png'):
            if _hash(client.download_artifacts(ids['parent'], artifact)) != _hash(batch / artifact):
                raise ValueError('Parent artifact mismatch')
    if len(all_ids) != 36 or len(set(all_ids)) != 36:
        raise ValueError('Run identities are not unique')
    return {'parents': 6, 'children': 30, 'pipelines': 30}


def publish_latest(bundle, manifest, client, pointer=None):
    """Audit before atomically replacing only the adjustment pointer."""
    # Audita antes de publicar el puntero de ajustes; no vuelve a entrenar.
    audit_saved_results(bundle, manifest, client)
    path = Path(pointer or Path(manifest['batch_dir']).parent.parent / 'latest_comparison.json')
    if path.name != 'latest_comparison.json' or path.parent.name == 'training':
        raise ValueError('Refusing original training pointer')
    path.parent.mkdir(parents=True, exist_ok=True)
    candidate = path.with_name(f'.candidate_{uuid.uuid4().hex}.json')
    try:
        candidate.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        os.replace(candidate, path)
    finally:
        if candidate.exists():
            candidate.unlink()
