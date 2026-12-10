"""Synthetic fold models only; no native BART artifacts are loaded."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from project_tools.all_stages.audit_models import validate_models


class ModelEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.features = ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount']
        n = 1501
        self.data = pd.DataFrame({key: np.arange(n, dtype=float) + i for i, key in enumerate(self.features)})
        self.data['Class'] = [i % 2 for i in range(n)]
        self.data.loc[1500, self.features] = 1e12
        self.indices = pd.DataFrame({'row_index': range(n), 'partition': ['development'] * 1500 + ['test'],
                                     'validation_fold': [i % 5 for i in range(1500)] + [-1]})
        self.config = {'algorithm': 'dummy', 'params': {'strategy': 'constant', 'constant': 0}}
        self.models = []
        self.oof = [{'row_index': i, 'fold': i % 5, 'y_true': i % 2, 'y_pred': 0} for i in reversed(range(1500))]
        for fold in range(5):
            train = self.indices.query("partition == 'development' and validation_fold != @fold").row_index
            model = Pipeline([('scaler', StandardScaler()), ('classifier', DummyClassifier(**self.config['params']))])
            model.fit(self.data.iloc[train][self.features], self.data.iloc[train]['Class'])
            path = self.root / f'{fold}.pkl'
            joblib.dump(model, path)
            self.models.append(str(path))
        self.stage = {'context': {'data': self.data, 'indices': self.indices}, 'manifest': {}}
        self.metrics = {'configurations': {'synthetic': {'configuration': self.config, 'models': self.models,
                                                         'folds': [], 'oof': self.oof}}}

    def test_replays_all_without_fit_or_heldout_features(self):
        original = Pipeline.predict
        calls = []
        def checked(model, x):
            self.assertLessEqual(len(x), 256)
            self.assertFalse((x == 1e12).any().any())
            calls.extend(x.index.tolist())
            return original(model, x)
        with patch.object(StandardScaler, 'fit', side_effect=AssertionError('fit')), \
             patch.object(Pipeline, 'predict', checked):
            result = validate_models(self.stage, self.metrics)
        self.assertEqual(result['models_verified'], 5)
        self.assertEqual(result['total_validation_predictions_replayed'], 1500)
        self.assertEqual(result['bart_sampled_predictions'], 0)
        self.assertEqual(sorted(calls), list(range(1500)))
        self.assertEqual(len(calls), 1500)
        self.assertEqual(len(result['model_sha256']['synthetic']), 5)

    def test_rejects_tampering(self):
        for change in ('scaler', 'params', 'prediction', 'hash'):
            with self.subTest(change=change):
                model = joblib.load(self.models[0])
                if change == 'scaler':
                    model.named_steps['scaler'].mean_[0] += 1
                    joblib.dump(model, self.models[0])
                elif change == 'params':
                    self.config['params']['constant'] = 1
                elif change == 'prediction':
                    self.oof[-1]['y_pred'] = 1
                else:
                    self.stage['manifest']['artifact_sha256'] = {'0.pkl': '0' * 64}
                    self.stage['batch_dir'] = self.root
                with self.assertRaises(ValueError):
                    validate_models(self.stage, self.metrics)
                if change == 'scaler':
                    model.named_steps['scaler'].mean_[0] -= 1
                    joblib.dump(model, self.models[0])
                elif change == 'params':
                    self.config['params']['constant'] = 0
                elif change == 'prediction':
                    self.oof[-1]['y_pred'] = 0

    def test_synthetic_bart_sampling_is_balanced_and_bounded(self):
        self.config['algorithm'] = 'bart'
        self.config['params'] = {'num_mcmc': 250, 'general_params': {'num_chains': 4, 'random_seed': 42},
                                 'mean_forest_params': {'num_trees': 200}}
        original_load = joblib.load
        seen = []
        case = self
        class FakeClassifier:
            def get_params(self, deep=True):
                return case.config['params']
        class FakeBartPipeline:
            def __init__(self, saved):
                self.saved = saved
                self.named_steps = {'scaler': saved.named_steps['scaler'], 'classifier': FakeClassifier()}
            def predict(self, x):
                case.assertLessEqual(len(x), 128)
                seen.append(x.index.tolist())
                return self.saved.predict(x)
        with patch('project_tools.all_stages.audit_models.joblib.load',
                   side_effect=lambda path: FakeBartPipeline(original_load(path))):
            result = validate_models(self.stage, self.metrics)
        self.assertEqual(result['models_verified'], 5)
        self.assertEqual(result['bart_sampled_predictions'], 640)
        for rows in seen:
            self.assertEqual(sum(self.data.iloc[rows]['Class']), 64)
            self.assertNotIn(1500, rows)


if __name__ == '__main__':
    unittest.main()
