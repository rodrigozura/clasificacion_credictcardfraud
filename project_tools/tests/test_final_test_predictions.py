import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from sklearn.pipeline import Pipeline

from project_tools.final_test.audit_predictions import verify_predictions
from project_tools.final_test.protocol import protocol_digest
from rf_xgb_adjustments.training import score_predictions


class PredictionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.eid = 'a' * 32
        self.out = self.root / 'artifacts/final_test/runs' / self.eid
        self.out.mkdir(parents=True)
        features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        self.context = {'data': pd.DataFrame({**{f: [0, 0, 0, 0] for f in features}, 'Class': [0, 1, 1, 0]}),
                        'indices': pd.DataFrame({'row_index': [0, 1, 2, 3], 'partition': ['development', 'development', 'test', 'test']}),
                        'provenance': {'source': 'source', 'index': 'index'}}
        ids = ['xgb_300_lr005_depth4_001', 'rf_depth20_003', 'knn_k3_003']
        models = [{'config_id': i, 'role': r, 'algorithm': a, 'params': {'n': n},
                   'selection_evidence': {'cv_mean': {'f1': 0.5}}}
                  for n, (i, r, a) in enumerate(zip(ids, ['primary', 'secondary', 'secondary'], ['xgb', 'rf', 'knn']))]
        self.protocol = {'models': models, 'data': {'features': features, 'target': 'Class', 'scaler': 'standard',
                         'source_sha256': 'source', 'split_index_sha256': 'index',
                         'counts': {'development': {'rows': 2, 'frauds': 1}, 'test': {'rows': 2, 'frauds': 1}}}}
        self.result = {'status': 'evaluated', 'evaluation_id': self.eid, 'protocol_digest': protocol_digest(self.protocol),
                       'dataset_identity': self.context['provenance'], 'models': {}, 'summary': [], 'confusion': [],
                       'paths': {'result': (self.out / 'result.json').relative_to(self.root).as_posix(), 'predictions': {}, 'results': {}}}
        for spec in models:
            config = spec['config_id']
            folder = self.out / 'results' / config
            folder.mkdir(parents=True)
            pd.DataFrame({'row_index': [2, 3], 'y_true': [1, 0], 'y_pred': [1, 0]}).to_csv(folder / 'predictions.csv', index=False)
            metrics = score_predictions([1, 0], [1, 0])
            for name, value in [('metrics', metrics), ('confusion', {'labels': [0, 1], 'positive_class': 1, 'matrix': metrics['confusion_matrix']}), ('params', spec['params'])]:
                (folder / (name + '.json')).write_text(json.dumps(value), encoding='utf-8')
            info = {'run_id': 'run', 'model_path': 'unused', 'model_sha256': 'unused'}
            for name, ext in [('predictions', 'csv'), ('metrics', 'json'), ('confusion', 'json'), ('params', 'json')]:
                path = folder / (name + '.' + ext)
                info[name + '_path'] = path.relative_to(self.root).as_posix()
                info[name + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            self.result['models'][config] = info
            self.result['paths']['predictions'][config] = info['predictions_path']
            self.result['paths']['results'][config] = info['metrics_path']
            self.result['summary'].append({'config_id': config, 'role': spec['role'], 'algorithm': spec['algorithm'],
                **{'test_' + k: metrics[k] for k in ('recall', 'precision', 'f1', 'accuracy')}, 'fit_seconds': 1.0,
                'prediction_seconds': 0.1, 'cv_f1_mean': 0.5, 'development_rows': 2, 'test_rows': 2})
            self.result['confusion'].append({'config_id': config, 'role': spec['role'], 'tn': 1, 'fp': 0, 'fn': 0, 'tp': 1})
        pd.DataFrame(self.result['summary']).to_csv(self.out / 'summary.csv', index=False)

    def check(self):
        return verify_predictions(self.root, self.protocol, self.result, self.context)

    def change(self, name, value):
        info = next(iter(self.result['models'].values()))
        path = self.root / info[name + '_path']
        if name == 'predictions':
            value.to_csv(path, index=False)
        else:
            path.write_text(json.dumps(value), encoding='utf-8')
        info[name + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()

    def test_valid_is_read_only_and_never_predicts(self):
        before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.out.rglob('*') if p.is_file()}
        with patch.object(Pipeline, 'fit', side_effect=AssertionError), patch.object(Pipeline, 'predict', side_effect=AssertionError):
            first = self.check()
            self.assertEqual(first, self.check())
        json.dumps(first, allow_nan=False)
        self.assertEqual(before, {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in before})

    def test_bad_predictions_rejected(self):
        for indices, truth in [([2, 3], [0, 0]), ([2, 2], [1, 1]), ([0, 3], [0, 0])]:
            with self.subTest(indices=indices, truth=truth):
                self.change('predictions', pd.DataFrame({'row_index': indices, 'y_true': truth, 'y_pred': [1, 0]}))
                with self.assertRaises(ValueError):
                    self.check()

    def test_evidence_tampering_rejected(self):
        for name, value in [('metrics', {'accuracy': 0}), ('confusion', {'labels': [0, 1], 'positive_class': 1, 'matrix': [[0, 1], [0, 1]]}), ('params', {'n': 999})]:
            with self.subTest(name=name):
                original = (self.root / next(iter(self.result['models'].values()))[name + '_path']).read_text()
                self.change(name, value)
                with self.assertRaises(ValueError):
                    self.check()
                self.change(name, json.loads(original))
        next(iter(self.result['models'].values()))['predictions_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.check()

    def test_summary_and_paths_rejected(self):
        self.result['summary'][0]['test_f1'] = 0.5
        with self.assertRaises(ValueError):
            self.check()
        self.result['summary'][0]['test_f1'] = 1.0
        self.result['summary'][0]['fit_seconds'] = float('nan')
        with self.assertRaises(ValueError):
            self.check()
        self.result['summary'][0]['fit_seconds'] = 1.0
        info = next(iter(self.result['models'].values()))
        info['predictions_path'] = '../predictions.csv'
        with self.assertRaises(ValueError):
            self.check()

    def test_binary_and_protocol_counts_rejected(self):
        self.change('predictions', pd.DataFrame({'row_index': [2, 3], 'y_true': [1, 0], 'y_pred': [2, 0]}))
        with self.assertRaises(ValueError):
            self.check()
        self.change('predictions', pd.DataFrame({'row_index': [2, 3], 'y_true': [1, 0], 'y_pred': [1, 0]}))
        self.context['data'].loc[2, 'Class'] = 0
        with self.assertRaises(ValueError):
            self.check()
