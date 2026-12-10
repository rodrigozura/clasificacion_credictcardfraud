import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project_tools.final_test.fitting import fit_models, _json
from project_tools.tests.final_test_fixtures import synthetic_protocol

ROOT = Path(__file__).resolve().parents[2]


class SpyClassifier:
    def __init__(self, params):
        self.params = params

    def get_params(self, deep=True):
        return self.params.copy()

    def fit(self, x, y):
        self.rows = len(x)
        self.labels = list(y)
        return self

    def predict(self, x):
        raise AssertionError('No predictions allowed')


class FittingTests(unittest.TestCase):
    def test_real_xgboost_parameters_are_strict_json(self):
        from xgboost import XGBClassifier
        params = XGBClassifier().get_params()
        self.assertTrue(np.isnan(params['missing']))
        evidence = _json({'params': params, 'nested': np.array([np.nan, np.inf, -np.inf])})
        json.dumps(evidence, allow_nan=False)
        self.assertEqual(evidence['params']['missing'], {'__nonfinite_float__': 'nan'})
        self.assertEqual(evidence['nested'], [{'__nonfinite_float__': 'nan'},
                                              {'__nonfinite_float__': '+inf'},
                                              {'__nonfinite_float__': '-inf'}])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.out = self.root / 'artifacts/final_test/runs' / ('a' * 32)
        self.out.mkdir(parents=True)
        self.protocol = synthetic_protocol(ROOT)
        self.protocol['data']['counts']['development'] = {'rows': 5, 'frauds': 2}
        features = self.protocol['data']['features']
        self.data = pd.DataFrame(np.arange(210).reshape(7, 30), columns=features)
        self.data['Class'] = [0, 1, 0, 1, 0, 1, 0]
        self.indices = pd.DataFrame({'row_index': [6, 3, 5, 1, 4, 0, 2],
                                     'partition': ['test', 'development', 'test', 'development', 'development', 'development', 'development'],
                                     'validation_fold': [-1, 3, -1, 1, 4, 0, 2]})
        self.context = {'root': self.root, 'data': self.data, 'indices': self.indices,
                        'configurations': json.loads((ROOT / 'configs/training.json').read_text()),
                        'provenance': {'source': self.protocol['data']['source_sha256'],
                                       'index': self.protocol['data']['split_index_sha256']}}
        self.calls = []

    def factory(self, config):
        self.calls.append(copy.deepcopy(config))
        return Pipeline([('scaler', StandardScaler()), ('classifier', SpyClassifier(config['params']))])

    def test_all_development_once_and_persisted(self):
        result = fit_models(self.context, self.protocol, self.out, _pipeline_factory=self.factory)
        self.assertEqual(len(result['models']), 3)
        self.assertEqual(len(self.calls), 3)
        json.dumps(result, allow_nan=False)
        expected_hash = hashlib.sha256(np.array([0, 1, 2, 3, 4], dtype='<i8').tobytes()).hexdigest()
        for spec, call in zip(self.protocol['models'], self.calls):
            self.assertEqual(call['params'], spec['params'])
            info = result['models'][spec['config_id']]
            self.assertEqual(info['training_rows_sha256'], expected_hash)
            self.assertEqual(info['n_samples'], 5)
            self.assertEqual(info['feature_names'], self.protocol['data']['features'])
            self.assertEqual(info['label_counts'], {'0': 3, '1': 2})
            path = self.root / info['model_path']
            self.assertEqual(info['model_sha256'], hashlib.sha256(path.read_bytes()).hexdigest())
            model = joblib.load(path)
            self.assertEqual(model.named_steps['classifier'].rows, 5)
            self.assertEqual(model.named_steps['classifier'].labels, [0, 1, 0, 1, 0])
            np.testing.assert_allclose(info['scaler_mean'], self.data.iloc[:5, :30].mean().values)
            np.testing.assert_allclose(info['scaler_variance'], self.data.iloc[:5, :30].var(ddof=0).values)
        with self.assertRaises((ValueError, FileExistsError)):
            fit_models(self.context, self.protocol, self.out, _pipeline_factory=self.factory)

    def test_bad_counts_and_mutated_parameters_rejected_before_fit(self):
        self.protocol['data']['counts']['development']['rows'] += 1
        with self.assertRaises(ValueError):
            fit_models(self.context, self.protocol, self.out, _pipeline_factory=self.factory)
        self.protocol['data']['counts']['development']['rows'] -= 1
        self.protocol['models'][1]['params']['max_depth'] = 21
        with self.assertRaises(ValueError):
            fit_models(self.context, self.protocol, self.out, _pipeline_factory=self.factory)
        self.assertEqual(self.calls, [])

    def test_output_must_be_owned(self):
        with self.assertRaises(ValueError):
            fit_models(self.context, self.protocol, self.root, _pipeline_factory=self.factory)


if __name__ == '__main__':
    unittest.main()
