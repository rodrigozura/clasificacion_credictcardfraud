"""Read-only verification of saved final-test prediction evidence."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from project_tools.final_test.protocol import protocol_digest
from rf_xgb_adjustments.training import score_predictions


def verify_predictions(root, protocol, result, context):
    """Verify prediction evidence only; this does not audit fitted models or tracking."""
    root = Path(root).resolve()
    eid = result['evaluation_id']
    ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
    specs = protocol['models']
    data_spec = protocol['data']
    features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
    if (not isinstance(eid, str) or not re.fullmatch(r'[0-9a-f]{32}', eid) or
            result['status'] != 'evaluated' or result['protocol_digest'] != protocol_digest(protocol) or
            [s['config_id'] for s in specs] != ids or
            [s['role'] for s in specs] != ['primary', 'secondary', 'secondary'] or
            set(result['models']) != set(ids) or data_spec['features'] != features or
            data_spec['target'] != 'Class' or result['dataset_identity'] != context['provenance'] or
            context['provenance'] != {'source': data_spec['source_sha256'], 'index': data_spec['split_index_sha256']}):
        raise ValueError('Protocol, identity, or model set mismatch')
    run = root / 'artifacts/final_test/runs' / eid

    def owned(relative, expected):
        if not isinstance(relative, str) or relative != expected.relative_to(root).as_posix():
            raise ValueError('Unexpected evidence path')
        if expected.resolve() != expected or not expected.is_file():
            raise ValueError('Evidence path is missing or follows a symlink')
        return expected

    def load(info, name, ext, folder):
        path = owned(info[name + '_path'], folder / (name + '.' + ext))
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != info[name + '_sha256']:
            raise ValueError('Evidence hash mismatch')
        return path, raw

    def number_equal(a, b):
        try:
            return math.isfinite(float(a)) and math.isfinite(float(b)) and abs(float(a) - float(b)) <= 1e-12
        except (ValueError, TypeError, OverflowError):
            return False

    indices, data = context['indices'], context['data']
    if (indices['row_index'].duplicated().any() or
            not indices['partition'].isin(['development', 'test']).all() or
            not pd.api.types.is_integer_dtype(indices['row_index'])):
        raise ValueError('Invalid partition indices')
    positions = {}
    for part in ('development', 'test'):
        rows = np.sort(indices.loc[indices['partition'] == part, 'row_index'].to_numpy())
        if not len(rows) or rows[0] < 0 or rows[-1] >= len(data):
            raise ValueError('Invalid row positions')
        labels = data.iloc[rows]['Class'].to_numpy()
        if (not np.isin(labels, [0, 1]).all() or len(rows) != data_spec['counts'][part]['rows'] or
                int(np.sum(labels == 1)) != data_spec['counts'][part]['frauds']):
            raise ValueError('Partition label counts mismatch')
        positions[part] = rows
    summary_path = owned((run / 'summary.csv').relative_to(root).as_posix(), run / 'summary.csv')
    summary = pd.read_csv(summary_path).to_dict('records')
    if (len(summary) != 3 or len(result['summary']) != 3 or len(result['confusion']) != 3 or
            {r['config_id'] for r in summary} != set(ids) or
            {r['config_id'] for r in result['summary']} != set(ids) or
            {r['config_id'] for r in result['confusion']} != set(ids)):
        raise ValueError('Incomplete summary or confusion records')
    if (result['paths']['result'] != (run / 'result.json').relative_to(root).as_posix() or
            set(result['paths']['predictions']) != set(ids) or set(result['paths']['results']) != set(ids)):
        raise ValueError('Unexpected result paths')
    verified, hashes, matrices = {}, {}, {}
    for spec in specs:
        config = spec['config_id']
        info = result['models'][config]
        folder = run / 'results' / config
        if (result['paths']['predictions'][config] != info['predictions_path'] or
                result['paths']['results'][config] != info['metrics_path']):
            raise ValueError('Inconsistent result paths')
        pred_path, _ = load(info, 'predictions', 'csv', folder)
        _, metric_raw = load(info, 'metrics', 'json', folder)
        _, matrix_raw = load(info, 'confusion', 'json', folder)
        _, params_raw = load(info, 'params', 'json', folder)
        predictions = pd.read_csv(pred_path)
        test = positions['test']
        if (list(predictions.columns) != ['row_index', 'y_true', 'y_pred'] or
                not pd.api.types.is_integer_dtype(predictions['row_index']) or
                not np.array_equal(predictions['row_index'].to_numpy(), test) or
                not np.array_equal(predictions['y_true'].to_numpy(), data.iloc[test]['Class'].to_numpy())):
            raise ValueError('Prediction row identity or truth mismatch')
        computed = score_predictions(predictions['y_true'], predictions['y_pred'])
        saved = json.loads(metric_raw)
        cm = computed['confusion_matrix']
        if (set(saved) != set(computed) or
                any(not number_equal(saved[k], computed[k]) for k in ('accuracy', 'precision', 'recall', 'f1')) or
                saved['precision_undefined'] is not computed['precision_undefined'] or saved['confusion_matrix'] != cm or
                json.loads(matrix_raw) != {'labels': [0, 1], 'positive_class': 1, 'matrix': cm} or
                json.loads(params_raw) != spec['params']):
            raise ValueError('Metric, matrix, or parameter mismatch')
        matrix = {'config_id': config, 'role': spec['role'], 'tn': cm[0][0], 'fp': cm[0][1], 'fn': cm[1][0], 'tp': cm[1][1]}
        if next(r for r in result['confusion'] if r['config_id'] == config) != matrix:
            raise ValueError('Result confusion mismatch')
        expected = {'config_id': config, 'role': spec['role'], 'algorithm': spec['algorithm'],
                    **{'test_' + k: computed[k] for k in ('accuracy', 'precision', 'recall', 'f1')},
                    'cv_f1_mean': spec['selection_evidence']['cv_mean']['f1'],
                    'development_rows': len(positions['development']), 'test_rows': len(test)}
        for row in (next(r for r in summary if r['config_id'] == config),
                    next(r for r in result['summary'] if r['config_id'] == config)):
            if (set(row) != set(expected) | {'fit_seconds', 'prediction_seconds'} or
                    any(row[k] != v if isinstance(v, str) else not number_equal(row[k], v) for k, v in expected.items()) or
                    any(not number_equal(row[k], row[k]) or float(row[k]) < 0 for k in ('fit_seconds', 'prediction_seconds'))):
                raise ValueError('Summary mismatch')
        csv_row = next(r for r in summary if r['config_id'] == config)
        result_row = next(r for r in result['summary'] if r['config_id'] == config)
        if any(not number_equal(csv_row[k], result_row[k]) for k in ('fit_seconds', 'prediction_seconds')):
            raise ValueError('Timing mismatch')
        verified[config], matrices[config], hashes[config] = computed, matrix, info['predictions_sha256']
    return {'summary': result['summary'], 'confusion': matrices, 'metrics': verified,
            'prediction_sha256': hashes, 'verified_counts': {k: len(v) for k, v in positions.items()}}
