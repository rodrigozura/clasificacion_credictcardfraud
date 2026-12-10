import contextlib
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from rf_xgb_adjustments.training import FEATURES, score_predictions
from stage3_comparison.registry import resolve_configurations
from stage3_comparison.training import build_pipeline, fit_development_folds


ROOT = Path(__file__).resolve().parents[2]


def synthetic_data():
    rng = np.random.RandomState(42)
    data = pd.DataFrame(rng.normal(size=(65, len(FEATURES))), columns=FEATURES)
    data['Class'] = np.arange(65) % 2
    # Reserved rows have conspicuous values and are never used in fitting.
    data.loc[50:, FEATURES] = 10000
    indices = pd.DataFrame({'row_index': np.arange(65),
                            'partition': ['development'] * 50 + ['test'] * 15,
                            'validation_fold': list(np.arange(50) % 5) + [-1] * 15})
    # Deliberately permute development rows to exercise exact validation ordering.
    indices = indices.sample(frac=1, random_state=7).reset_index(drop=True)
    return data, indices


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configs = resolve_configurations(ROOT)

    def test_five_families_fresh_and_resolved_parameters(self):
        for config in self.configs.values():
            first, second = build_pipeline(config), build_pipeline(config)
            self.assertIsNot(first.named_steps['scaler'], second.named_steps['scaler'])
            self.assertIsNot(first.named_steps['classifier'], second.named_steps['classifier'])
            params = first.named_steps['classifier'].get_params()
            for key, value in config['params'].items():
                self.assertEqual(params[key], value)
            self.assertEqual(clone(first).get_params()['classifier'].get_params(), params)
        self.assertEqual(self.configs['logistic_c01_003']['params']['C'], 0.1)
        xgb = self.configs['xgb_300_lr005_depth2_003']['params']
        self.assertEqual((xgb['n_estimators'], xgb['learning_rate'], xgb['max_depth']), (300, 0.05, 2))
        with self.assertRaises(ValueError):
            build_pipeline({'algorithm': 'unknown', 'params': {}})

    def test_folds_use_only_development_rows_and_fresh_train_scalers(self):
        data, indices = synthetic_data()
        observed = []
        contexts = []

        @contextlib.contextmanager
        def context(fold):
            contexts.append(fold)
            yield f'run-{fold}'

        def sink(pipeline, info, predictions, run):
            observed.append((pipeline, info, predictions.copy(), run))

        result = fit_development_folds(data, indices, self.configs['tree_depth10_003'],
                                       fold_context=context, fold_sink=sink)
        self.assertEqual(contexts, list(range(5)))
        self.assertEqual(len({id(item[0]) for item in observed}), 5)
        self.assertEqual(len({id(item[0].named_steps['scaler']) for item in observed}), 5)
        for fold, (pipeline, info, predictions, run) in enumerate(observed):
            dev = indices[indices.partition == 'development']
            train = dev.loc[dev.validation_fold != fold, 'row_index']
            val = dev.loc[dev.validation_fold == fold, 'row_index']
            np.testing.assert_allclose(pipeline.named_steps['scaler'].mean_, data.loc[train, FEATURES].mean())
            self.assertEqual(info['scaler_samples'], len(train))
            self.assertEqual(predictions.row_index.tolist(), val.tolist())
            self.assertEqual(run, f'run-{fold}')
        self.assertEqual(set(result['oof'].row_index), set(range(50)))
        self.assertFalse(result['oof'].row_index.duplicated().any())
        self.assertEqual(len(result['pipelines']), 5)
        self.assertAlmostEqual(result['summary']['cv_f1_mean'], np.mean([x['f1'] for x in result['folds']]))

    def test_retain_false_and_thread_limit(self):
        data, indices = synthetic_data()
        with patch('stage3_comparison.training.threadpool_limits') as limit:
            limit.return_value = contextlib.nullcontext()
            result = fit_development_folds(data, indices, self.configs['tree_depth10_003'], retain_pipelines=False)
        limit.assert_called_once_with(limits=2)
        self.assertEqual(result['pipelines'], [])

    def test_knn_prediction_blocks_are_equivalent_and_ordered(self):
        rng = np.random.RandomState(5)
        x = pd.DataFrame(rng.normal(size=(290, len(FEATURES))), columns=FEATURES)
        y = np.arange(290) % 2
        pipeline = build_pipeline(self.configs['knn_distance_003'])
        pipeline.fit(x, y)
        expected = Pipeline.predict(pipeline, x)
        original = Pipeline.predict
        sizes = []

        def record(model, block, **kwargs):
            sizes.append(len(block))
            return original(model, block, **kwargs)

        with patch.object(Pipeline, 'predict', new=record):
            actual = pipeline.predict(x)
        self.assertEqual(sizes, [256, 34])
        np.testing.assert_array_equal(actual, expected)

    def test_knn_fold_predictions_keep_validation_order(self):
        data, indices = synthetic_data()
        dev = indices[indices.partition == 'development']

        def sink(pipeline, info, predictions, _run):
            fold = info['fold']
            val = dev.loc[dev.validation_fold == fold, 'row_index']
            self.assertEqual(predictions.row_index.tolist(), val.tolist())
            expected = Pipeline.predict(pipeline, data.loc[val, FEATURES])
            np.testing.assert_array_equal(predictions.y_pred, expected)
            self.assertTrue((predictions.row_index < 50).all())

        result = fit_development_folds(data, indices, self.configs['knn_k3_003'], fold_sink=sink)
        self.assertEqual(len(result['folds']), 5)

    def test_undefined_precision_is_explicit(self):
        score = score_predictions([0, 1], [0, 0])
        self.assertTrue(score['precision_undefined'])
        self.assertEqual(score['precision'], 0.0)
