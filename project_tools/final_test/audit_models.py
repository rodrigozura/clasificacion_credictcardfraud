"""Read-only inspection of fitted models and their private tracking evidence."""
import hashlib
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

import joblib
import numpy as np

from project_tools.final_test.fitting import _json, _sha
from project_tools.final_test.protocol import protocol_digest


def _same(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return a == b


def verify_models_tracking(root, protocol, result, fit_bundle, context):
    """Inspect exactly three saved models and runs without fitting or predicting."""
    root = Path(root).resolve()
    eid = result['evaluation_id']
    ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
    declarations = [('xgboost_001', {'n_estimators': 300, 'learning_rate': .05, 'max_depth': 4}),
                    ('random_forest_001', {'max_depth': 20}), ('knn_001', {'n_neighbors': 3})]
    specs = protocol['models']
    features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    digest = protocol_digest(protocol)
    if (not isinstance(eid, str) or not re.fullmatch(r'[0-9a-f]{32}', eid) or
            result['status'] != 'evaluated' or result['protocol_digest'] != digest or
            [s['config_id'] for s in specs] != ids or [s['role'] for s in specs] != ['primary', 'secondary', 'secondary'] or
            set(result['models']) != set(ids) or set(fit_bundle['models']) != set(ids) or
            protocol['data']['features'] != features or protocol['data']['target'] != 'Class' or
            fit_bundle['feature_names'] != features or fit_bundle['provenance'] != context['provenance'] or
            context['provenance'] != {'source': protocol['data']['source_sha256'], 'index': protocol['data']['split_index_sha256']}):
        raise ValueError('Protocol or evidence identity mismatch')
    run = root / 'artifacts/final_test/runs' / eid
    if run.resolve() != run or not run.is_dir():
        raise ValueError('Invalid evaluation directory')
    indices = context['indices']
    if (indices['row_index'].duplicated().any() or not indices['partition'].isin(['development', 'test']).all() or
            not np.issubdtype(indices['row_index'].dtype, np.integer)):
        raise ValueError('Invalid partition indices')
    dev = np.sort(indices.loc[indices['partition'] == 'development', 'row_index'].to_numpy())
    test = indices.loc[indices['partition'] == 'test', 'row_index'].to_numpy()
    if (not len(dev) or not len(test) or min(dev.min(), test.min()) < 0 or
            max(dev.max(), test.max()) >= len(context['data']) or
            len(dev) != protocol['data']['counts']['development']['rows'] or
            len(test) != protocol['data']['counts']['test']['rows']):
        raise ValueError('Invalid partition positions or counts')
    development = context['data'].iloc[dev]
    labels = development['Class'].to_numpy()
    counts = {'0': int(np.sum(labels == 0)), '1': int(np.sum(labels == 1))}
    row_hash = hashlib.sha256(np.asarray(dev, dtype='<i8').tobytes()).hexdigest()
    if (sum(counts.values()) != len(dev) or counts['1'] != protocol['data']['counts']['development']['frauds'] or
            fit_bundle['development_counts'] != counts or fit_bundle['development_rows'] != len(dev) or
            fit_bundle['training_rows_sha256'] != row_hash):
        raise ValueError('Development evidence mismatch')
    values = development.loc[:, features].to_numpy()
    mean, variance = values.mean(axis=0), values.var(axis=0)
    del values, development
    summaries = {r['config_id']: r for r in result['summary']}
    matrices = {r['config_id']: r for r in result['confusion']}
    if (len(result['summary']) != 3 or len(result['confusion']) != 3 or
            set(summaries) != set(ids) or set(matrices) != set(ids)):
        raise ValueError('Incomplete result records')
    run_ids = [result['models'][i]['run_id'] for i in ids]
    if len(set(run_ids)) != 3 or any(not re.fullmatch(r'[0-9a-f]{32}', r) for r in run_ids):
        raise ValueError('Invalid run identifiers')
    db = run / 'mlflow/mlflow.db'
    if db.resolve() != db or not db.is_file():
        raise ValueError('Invalid private tracking database')
    con = sqlite3.connect(db.as_uri() + '?mode=ro', uri=True)
    errors = {'mean': 0., 'variance': 0.}
    hashes, uris = {}, {}
    try:
        rows = con.execute('SELECT r.run_uuid, r.status, r.artifact_uri, e.name FROM runs r JOIN experiments e ON r.experiment_id=e.experiment_id').fetchall()
        if len(rows) != 3 or {r[0] for r in rows} != set(run_ids):
            raise ValueError('Unexpected tracking runs')
        runs = {r[0]: r[1:] for r in rows}
        for spec, (source, overrides) in zip(specs, declarations):
            config = spec['config_id']
            info, saved = fit_bundle['models'][config], result['models'][config]
            base = context['configurations'][source]
            expected = {**base['params'], **overrides}
            if (spec['params'] != expected or spec['algorithm'] != base['algorithm'] or
                    info['source_config_id'] != source or info['configured_params'] != expected or
                    info['role'] != spec['role'] or info['algorithm'] != spec['algorithm'] or
                    info['feature_names'] != features or info['n_samples'] != len(dev) or
                    info['label_counts'] != counts or info['training_rows_sha256'] != row_hash):
                raise ValueError('Fitted model metadata mismatch')
            start = datetime.fromisoformat(info['fit_started_utc'])
            end = datetime.fromisoformat(info['fit_finished_utc'])
            if start.tzinfo is None or end.tzinfo is None or end < start or not math.isfinite(info['fit_seconds']) or info['fit_seconds'] < 0:
                raise ValueError('Invalid fitting timing')
            path = run / 'models' / config / 'pipeline.pkl'
            if (info['model_path'] != path.relative_to(root).as_posix() or saved['model_path'] != info['model_path'] or
                    path.resolve() != path or not path.is_file() or _sha(path) != info['model_sha256'] or
                    saved['model_sha256'] != info['model_sha256']):
                raise ValueError('Model path or hash mismatch')
            pipeline = joblib.load(path)
            scaler, classifier = pipeline.named_steps['scaler'], pipeline.named_steps['classifier']
            params = _json(classifier.get_params())
            if (not _same(params, info['classifier_params']) or any(k not in params or not _same(params[k], _json(v)) for k, v in expected.items()) or
                    int(scaler.n_samples_seen_) != len(dev) or scaler.n_features_in_ != len(features) or
                    list(scaler.feature_names_in_) != features):
                raise ValueError('Pipeline parameters or scaler identity mismatch')
            for key, actual, target, metadata in (('mean', scaler.mean_, mean, info['scaler_mean']),
                                                  ('variance', scaler.var_, variance, info['scaler_variance'])):
                if not np.allclose(actual, target) or not np.allclose(metadata, target):
                    raise ValueError('Scaler statistics mismatch')
                errors[key] = max(errors[key], float(np.max(np.abs(actual - target))))
            del pipeline, scaler, classifier
            rid = saved['run_id']
            status, uri, experiment = runs[rid]
            artifact = run / 'mlflow/artifacts' / rid / 'artifacts'
            parsed = urlsplit(uri)
            decoded = unquote(parsed.path)
            if re.match(r'^/[A-Za-z]:/', decoded):
                decoded = decoded[1:]
            if (status != 'FINISHED' or experiment != 'creditcardfraud_final_test' or parsed.scheme != 'file' or
                    parsed.netloc not in ('', 'localhost') or parsed.query or parsed.fragment or
                    Path(decoded).resolve() != artifact or artifact.resolve() != artifact or
                    not (artifact / 'model/pipeline.pkl').is_file() or
                    (artifact / 'model/pipeline.pkl').resolve() != artifact / 'model/pipeline.pkl' or
                    _sha(artifact / 'model/pipeline.pkl') != info['model_sha256']):
                raise ValueError('Tracking artifact mismatch')
            def entries(table):
                pairs = con.execute(f'SELECT key, value FROM {table} WHERE run_uuid=?', (rid,)).fetchall()
                if len(pairs) != len(dict(pairs)):
                    raise ValueError('Duplicate tracking keys')
                return dict(pairs)
            evidence = spec['selection_evidence']
            tags = {'batch_id': eid, 'config_id': config, 'algorithm': spec['algorithm'], 'stage': 'final_test',
                    'role': spec['role'], 'fit_scope': 'all_development', 'evaluation_id': eid, 'protocol_sha256': digest,
                    'source_cv_batch_id': evidence['batch_id'], 'source_cv_parent_id': evidence['parent_id']}
            params_expected = {**expected, 'training_scope': 'all_development', 'n_features': len(features),
                               'development_rows': len(dev), 'test_rows': len(test)}
            actual_tags, actual_params, actual_metrics = entries('tags'), entries('params'), entries('metrics')
            metrics = {k: summaries[config][k] for k in ('test_accuracy', 'test_precision', 'test_recall', 'test_f1', 'fit_seconds', 'prediction_seconds')}
            metrics.update({k: matrices[config][k] for k in ('tn', 'fp', 'fn', 'tp')})
            if (any(actual_tags.get(k) != v for k, v in tags.items()) or
                    any(actual_params.get(k) != str(v) for k, v in params_expected.items()) or
                    metrics['fit_seconds'] != info['fit_seconds'] or
                    any(k not in actual_metrics or not math.isfinite(float(actual_metrics[k])) or
                        not math.isclose(float(actual_metrics[k]), float(v), rel_tol=1e-12, abs_tol=1e-12) for k, v in metrics.items())):
                raise ValueError('Tracking metadata or metrics mismatch')
            hashes[config], uris[config] = info['model_sha256'], uri
    finally:
        con.close()
    return {'model_count': 3, 'run_count': 3, 'max_scaler_errors': errors, 'model_sha256': hashes, 'artifact_uris': uris}
