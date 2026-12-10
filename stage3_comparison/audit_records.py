"""Read-only validation of Stage 3 record evidence; model replay is separate."""

import ast
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sqlite3

import pandas as pd

from rf_xgb_adjustments.training import METRICS, score_predictions, summarize_folds, validate_oof
from stage3_comparison.production import _hash_file, _historical_inventory, verify_run_snapshot
from stage3_comparison.registry import DECLARATIONS, resolve_configurations
from stage3_comparison.training import build_pipeline


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _close(actual, expected, label):
    try:
        value = float(actual)
        target = float(expected)
    except (TypeError, ValueError):
        raise ValueError(f'Invalid numeric value: {label}') from None
    _require(math.isfinite(value) and math.isfinite(target)
             and math.isclose(value, target, rel_tol=0, abs_tol=1e-12), label)


def _batch_file(batch, relative):
    path = (batch / relative).resolve()
    _require(path.is_relative_to(batch) and path != batch, 'Invalid batch artifact path')
    return path


def _read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def _table(connection, table, run_id):
    rows = connection.execute(f'SELECT key, value FROM {table} WHERE run_uuid=?', (run_id,)).fetchall()
    _require(len(rows) == len(dict(rows)), f'Duplicate {table} keys')
    return dict(rows)


def _check_run(db, run_id, experiment, tags, params, metrics):
    row = db.execute('SELECT status, experiment_id FROM runs WHERE run_uuid=?', (run_id,)).fetchone()
    _require(row is not None and row[0] == 'FINISHED' and str(row[1]) == str(experiment),
             'Run status or experiment mismatch')
    actual_tags = _table(db, 'tags', run_id)
    _require(all(actual_tags.get(key) == str(value) for key, value in tags.items()), 'Run tags mismatch')
    if tags['role'] == 'cv_summary':
        _require('mlflow.parentRunId' not in actual_tags and 'fold' not in actual_tags,
                 'Unexpected parent run linkage')
    _require(_table(db, 'params', run_id) == params, 'Run parameters mismatch')
    actual_metrics = _table(db, 'latest_metrics', run_id)
    for key, value in metrics.items():
        _close(actual_metrics.get(key), value, f'Run metric {key} mismatch')


def audit_records(root, batch_id, data, indices):
    """Validate saved records without fitting or loading models.

    Return the manifest and per-configuration verified fold records and OOF rows.
    Input provenance and fitted model behavior must be audited by the caller.
    """
    root = Path(root).resolve()
    _require(isinstance(batch_id, str) and len(batch_id) == 32
             and all(c in '0123456789abcdef' for c in batch_id), 'Invalid batch ID')
    batch = root / 'artifacts/stage3_comparison/batches' / batch_id
    batch = batch.resolve()
    manifest = _read_json(batch / 'manifest.json')
    _require(manifest['batch_id'] == batch_id and Path(manifest['batch_dir']).resolve() == batch,
             'Batch identity mismatch')
    _require(manifest['baseline_path'] == 'baseline.json'
             and manifest['comparison_path'] == 'comparison.csv', 'Unexpected evidence paths')
    baseline = _read_json(batch / 'baseline.json')
    _require(baseline['source_sha256'] == manifest['source_sha256'], 'Source snapshot mismatch')
    for name, digest in baseline['source_sha256'].items():
        _require(Path(name).is_absolute() and _hash_file(name) == digest, 'Source hash mismatch')
    inventory = _historical_inventory(root)
    _require(all(inventory.get(name) == metadata for name, metadata in
                 baseline['historical_artifact_inventory'].items()), 'Historical artifact inventory mismatch')
    for name, digest in manifest['artifact_sha256'].items():
        _require(_hash_file(_batch_file(batch, name)) == digest, f'Artifact hash mismatch: {name}')
    required = {'baseline.json', 'comparison.csv'}
    configs = resolve_configurations(root)
    _require(set(configs) == set(DECLARATIONS) and manifest['configurations'] == configs
             and set(manifest['results']) == set(configs) and set(manifest['run_ids']) == set(configs),
             'Registry mismatch')
    database = root / 'artifacts/training/mlflow/mlflow.db'
    _require(manifest['tracking_uri'] == 'sqlite:///' + database.as_posix(), 'Tracking URI mismatch')
    verify_run_snapshot(database, baseline['run_snapshot'])
    _require(data.index.equals(pd.RangeIndex(len(data))), 'Data must use positional row indices')
    _require(not indices.row_index.duplicated().any() and set(indices.row_index) == set(range(len(data)))
             and set(indices.partition).issubset({'development', 'test'}), 'Invalid split indices')
    dev = indices.loc[indices.partition == 'development', ['row_index', 'validation_fold']].copy()
    _require(set(dev.validation_fold) == set(range(5)), 'Invalid development folds')
    comparison = pd.read_csv(batch / 'comparison.csv')
    _require(len(comparison) == 7 and not comparison.config_id.duplicated().any()
             and set(comparison.config_id) == set(configs), 'Comparison rows mismatch')
    comparison = comparison.set_index('config_id')
    all_ids = [run for ids in manifest['run_ids'].values() for run in [ids['parent'], *ids['children']]]
    _require(len(all_ids) == 42 and len(set(all_ids)) == 42, 'Expected 42 unique run IDs')
    verified = {}
    with closing(sqlite3.connect(database.resolve().as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('BEGIN')
        current_ids = {row[0] for row in db.execute('SELECT run_uuid FROM runs')}
        _require(current_ids - set(baseline['run_snapshot']['run_ids']) == set(all_ids),
                 'New run IDs mismatch')
        for name, config in configs.items():
            result, ids = manifest['results'][name], manifest['run_ids'][name]
            _require(len(ids['children']) == 5 and len(result['folds']) == 5
                     and len(result['models']) == 5, 'Expected five folds and models')
            _require(result['oof_path'] == f'{name}_oof.csv'
                     and result['folds_path'] == f'{name}_folds.csv', 'Evidence path mismatch')
            required.update((result['oof_path'], result['folds_path']))
            oof = pd.read_csv(_batch_file(batch, result['oof_path']))
            _require(list(oof.columns) == ['row_index', 'fold', 'y_true', 'y_pred'], 'OOF columns mismatch')
            validate_oof(oof, dev, data['Class'])
            csv_folds = pd.read_csv(_batch_file(batch, result['folds_path']))
            _require(len(csv_folds) == 5 and set(csv_folds['fold']) == set(range(5)), 'Fold CSV mismatch')
            csv_folds = csv_folds.set_index('fold')
            params = {key: str(value) for key, value in build_pipeline(config).get_params(deep=True).items()
                      if key.startswith(('classifier__', 'scaler__'))}
            tags = {'comparison_scope': 'stage3_comparison', 'logical_stage': '003',
                    'source_batch_id': manifest['source_batch_id'], 'source_config_id': config['source'],
                    'reference_config_id': config['reference'], 'batch_id': batch_id, 'config_id': name,
                    'algorithm': config['algorithm'], 'stage': 'cv'}
            scores = []
            for fold, record in enumerate(result['folds']):
                _require(record['fold'] == fold and record['child_run_id'] == ids['children'][fold],
                         'Fold identity mismatch')
                model = result['models'][fold]
                _require(Path(model['path']) == Path(name) / f'fold_{fold}' / 'pipeline.pkl', 'Model path mismatch')
                required.add(model['path'])
                _require(_hash_file(_batch_file(batch, model['path'])) == model['sha256'], 'Model hash mismatch')
                part = oof[oof.fold == fold]
                score = score_predictions(part.y_true, part.y_pred)
                scores.append(score)
                for metric in METRICS:
                    _close(record[metric], score[metric], 'Fold metric mismatch')
                    _close(csv_folds.loc[fold, metric], score[metric], 'Fold CSV metric mismatch')
                _require(record['confusion_matrix'] == score['confusion_matrix']
                         and ast.literal_eval(csv_folds.loc[fold, 'confusion_matrix']) == score['confusion_matrix']
                         and record['precision_undefined'] == score['precision_undefined']
                         and str(csv_folds.loc[fold, 'precision_undefined']) == str(score['precision_undefined']),
                         'Fold confusion matrix or precision flag mismatch')
                train = dev.loc[dev.validation_fold != fold, 'row_index'].to_numpy()
                val = dev.loc[dev.validation_fold == fold, 'row_index'].to_numpy()
                expected_counts = {'train_rows': len(train), 'validation_rows': len(val),
                                   'train_frauds': int(data.loc[train, 'Class'].sum()),
                                   'validation_frauds': int(data.loc[val, 'Class'].sum()),
                                   'scaler_samples': len(train)}
                for key, value in expected_counts.items():
                    _close(record[key], value, f'Fold {key} mismatch')
                    _close(csv_folds.loc[fold, key], value, f'Fold CSV {key} mismatch')
                for key in ('fit_seconds', 'prediction_seconds'):
                    _close(csv_folds.loc[fold, key], record[key], f'Fold CSV {key} mismatch')
                    _require(float(record[key]) >= 0, f'Invalid {key}')
                for key in ('scaler_mean', 'scaler_variance'):
                    saved = ast.literal_eval(csv_folds.loc[fold, key])
                    _require(len(saved) == len(record[key]), f'Fold CSV {key} length mismatch')
                    for actual, expected in zip(saved, record[key]):
                        _close(actual, expected, f'Fold CSV {key} mismatch')
                digest = hashlib.sha256(train.astype('<i8').tobytes()).hexdigest()
                _require(record['training_rows_sha256'] == digest
                         and csv_folds.loc[fold, 'training_rows_sha256'] == digest, 'Training row hash mismatch')
                _require({k: v for k, v in record['get_params'].items()
                          if k.startswith(('classifier__', 'scaler__'))} == params, 'Fold parameters mismatch')
                _check_run(db, ids['children'][fold], manifest['experiment_id'],
                           {**tags, 'role': 'cv_fold', 'fold': fold, 'mlflow.parentRunId': ids['parent']},
                           params, {f'val_{key}': score[key] for key in METRICS})
            summary = summarize_folds(scores)
            _require(comparison.loc[name, 'algorithm'] == config['algorithm'], 'Comparison algorithm mismatch')
            for key, value in summary.items():
                _close(result['summary'][key], value, 'Summary mismatch')
                _close(comparison.loc[name, key], value, 'Comparison metric mismatch')
            _check_run(db, ids['parent'], manifest['experiment_id'], {**tags, 'role': 'cv_summary'}, params, summary)
            verified[name] = {'folds': result['folds'], 'oof': oof.to_dict(orient='records')}
    _require(required.issubset(manifest['artifact_sha256']), 'Missing artifact hashes')
    return {'manifest': manifest, 'records': verified}
