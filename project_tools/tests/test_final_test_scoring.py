import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from project_tools.tests import test_final_test_fitting as fitting_tests
from project_tools.final_test.receipt import ReceiptStore
from project_tools.final_test.scoring import evaluate_models


class Run:
    def __enter__(self):
        self.info = type('Info', (), {'run_id': 'run-id'})()
        return self

    def __exit__(self, *args):
        return False


class Tracker:
    instances = []

    def __init__(self, root, experiment_name):
        self.root, self.name, self.runs = root, experiment_name, []
        self.__class__.instances.append(self)

    def parent(self, batch, config, algorithm, tags=None):
        self.runs.append({'config': config, 'tags': tags, 'metrics': {}, 'artifacts': []})
        return Run()

    def log_params(self, values):
        self.runs[-1]['params'] = values

    def log_metrics(self, values):
        self.runs[-1]['metrics'].update(values)

    def log_artifact(self, path, artifact_path=None):
        self.runs[-1]['artifacts'].append((str(path), artifact_path))


class Predictor:
    def __init__(self, pipeline, calls, invalid=False):
        self.named_steps = pipeline.named_steps
        self.calls, self.invalid = calls, invalid

    def predict(self, x):
        self.calls.append(x.copy())
        return np.array([1, 2] if self.invalid else [1, 0])


class ScoringTests(unittest.TestCase):
    factory = fitting_tests.FittingTests.factory

    def setUp(self):
        fitting_tests.FittingTests.setUp(self)
        self.protocol['data']['counts']['test'] = {'rows': 2, 'frauds': 1}
        row_hash = hashlib.sha256(np.arange(5, dtype='<i8').tobytes()).hexdigest()
        self.bundle = {'models': {}, 'development_rows': 5, 'training_rows_sha256': row_hash,
                       'feature_names': self.protocol['data']['features'], 'provenance': self.context['provenance']}
        self.fake_pipelines = {}
        for spec, source in zip(self.protocol['models'], ('xgboost_001', 'random_forest_001', 'knn_001')):
            path = self.out / 'models' / spec['config_id'] / 'pipeline.pkl'
            path.parent.mkdir(parents=True)
            path.write_bytes(spec['config_id'].encode())
            pipeline = self.factory(spec)
            pipeline.named_steps['scaler'].n_samples_seen_ = 5
            self.fake_pipelines[path] = pipeline
            self.bundle['models'][spec['config_id']] = {
                'model_path': path.relative_to(self.root).as_posix(), 'model_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'source_config_id': source, 'role': spec['role'], 'algorithm': spec['algorithm'],
                'configured_params': spec['params'], 'classifier_params': spec['params'],
                'feature_names': self.bundle['feature_names'], 'n_samples': 5,
                'training_rows_sha256': row_hash, 'fit_seconds': 0.5}
        self.receipt = ReceiptStore(self.root)
        self.eid, self.nonce = 'a' * 32, 'owner'
        self.receipt.claim(self.protocol, self.eid, self.nonce)
        self.receipt.mark_fitted(self.protocol, self.eid, self.nonce,
                                 {k: v['model_path'] for k, v in self.bundle['models'].items()})
        self.receipt.mark_consumed(self.protocol, self.eid, self.nonce)
        self.predictions = []
        self.invalid = False
        self.loader = patch('project_tools.final_test.scoring.joblib.load', side_effect=lambda path: Predictor(self.fake_pipelines[path], self.predictions, self.invalid))
        self.loader.start()
        self.addCleanup(self.loader.stop)

    def evaluate(self, nonce=None):
        return evaluate_models(self.context, self.protocol, self.bundle, self.out, self.receipt,
                               self.eid, nonce or self.nonce, _tracking_factory=Tracker)

    def test_scoring_once_and_private_tracking(self):
        result = self.evaluate()
        self.assertEqual(len(self.predictions), 3)
        for x in self.predictions:
            self.assertEqual(list(x.index), [5, 6])
            self.assertNotIn('Class', x.columns)
        self.assertEqual(len(result['summary']), 3)
        self.assertEqual(len(result['confusion']), 3)
        self.assertEqual(result['summary'][0]['test_f1'], 1.0)
        for path in result['paths']['predictions'].values():
            records = pd.read_csv(self.root / path)
            self.assertEqual(records['row_index'].tolist(), [5, 6])
            self.assertEqual(records['y_true'].tolist(), [1, 0])
            self.assertEqual(records['y_pred'].tolist(), [1, 0])
        json.dumps(result, allow_nan=False)
        for run in Tracker.instances[-1].runs:
            self.assertEqual(run['tags']['stage'], 'final_test')
            self.assertIn(run['tags']['role'], ('primary', 'secondary'))
            self.assertIn('test_f1', run['metrics'])
            self.assertTrue(any(item[1] == 'model' for item in run['artifacts']))
        with self.assertRaises(FileExistsError):
            self.evaluate()
        self.assertEqual(len(self.predictions), 3)

    def test_wrong_owner_or_incomplete_bundle_never_predicts(self):
        with self.assertRaises(ValueError):
            self.evaluate('wrong')
        self.bundle['models'].pop(next(iter(self.bundle['models'])))
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertFalse(self.predictions)

    def test_unconsumed_receipt_refused(self):
        state = self.receipt.read()
        state.update(status='fitted', test_consumed=False)
        self.receipt.path.write_text(json.dumps(state), encoding='utf-8')
        with self.assertRaises(ValueError):
            self.evaluate()
        self.assertFalse(self.predictions)

    def test_invalid_prediction_cannot_retry(self):
        self.invalid = True
        with self.assertRaises(ValueError):
            self.evaluate()
        with self.assertRaises(FileExistsError):
            self.evaluate()
        self.assertEqual(len(self.predictions), 1)
