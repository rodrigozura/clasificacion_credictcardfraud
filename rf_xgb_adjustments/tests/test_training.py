import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from rf_xgb_adjustments.configurations import resolve_configurations
from rf_xgb_adjustments.training import (FEATURES, build_pipeline, fit_development_folds,
                                         score_predictions, summarize_folds, validate_oof)


ROOT = Path(__file__).resolve().parents[2]


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.configs = resolve_configurations(json.loads(
            (ROOT / 'configs/training.json').read_text(encoding='utf-8')))

    def test_fresh_pipelines_and_exact_parameters(self):
        for config in self.configs.values():
            a, b = build_pipeline(config), build_pipeline(config)
            self.assertIsNot(a.named_steps['scaler'], b.named_steps['scaler'])
            self.assertIsNot(a.named_steps['classifier'], b.named_steps['classifier'])
            model = a.named_steps['classifier']
            self.assertIsInstance(model, RandomForestClassifier if config['algorithm'] == 'random_forest' else XGBClassifier)
            for key, value in config['params'].items():
                self.assertEqual(model.get_params()[key], value)

    def test_population_std(self):
        folds = [{'accuracy': value, 'precision': value, 'recall': value, 'f1': value}
                 for value in [0., 1., 0., 1., 0.]]
        summary = summarize_folds(folds)
        self.assertAlmostEqual(summary['cv_f1_mean'], .4)
        self.assertAlmostEqual(summary['cv_f1_std'], np.std([0., 1., 0., 1., 0.], ddof=0))

    def test_oof_checks_truth_fold_and_unique_development_rows(self):
        dev = pd.DataFrame({'row_index': [1, 3], 'validation_fold': [0, 1]})
        truth = pd.Series([0, 1], index=[1, 3])
        oof = pd.DataFrame({'row_index': [1, 3], 'fold': [0, 1], 'y_true': [0, 1], 'y_pred': [1, 1]})
        validate_oof(oof, dev, truth)
        for column, value in [('row_index', 1), ('fold', 2), ('y_true', 0), ('y_pred', 2)]:
            bad = oof.copy()
            bad.loc[1, column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                validate_oof(bad, dev, truth)

    def test_scoring_undefined_precision_and_matrix(self):
        score = score_predictions([0, 1, 1], [0, 0, 0])
        self.assertTrue(score['precision_undefined'])
        self.assertEqual(score['precision'], 0)
        self.assertEqual(score['confusion_matrix'], [[1, 0], [2, 0]])
        with self.assertRaises(ValueError):
            score_predictions([0, 1], [0, 2])

    def test_fold_scalers_only_observe_training_development_rows(self):
        rows = 25
        data = pd.DataFrame({feature: np.arange(rows, dtype=float) for feature in FEATURES})
        data['Class'] = np.arange(rows) % 2
        data.loc[20:, FEATURES] = 1000000
        indices = pd.DataFrame({'row_index': np.arange(rows),
                                'partition': ['development'] * 20 + ['test'] * 5,
                                'validation_fold': [i % 5 for i in range(20)] + [-1] * 5})
        config = self.configs['rf_original_001']

        def fast_factory(spec):
            pipeline = build_pipeline(spec)
            pipeline.named_steps['classifier'].set_params(n_estimators=2)
            return pipeline

        result = fit_development_folds(data, indices, config, fast_factory)
        self.assertEqual(len(result['pipelines']), 5)
        self.assertEqual(set(result['oof'].row_index), set(range(20)))
        for fold, detail in enumerate(result['folds']):
            train = [i for i in range(20) if i % 5 != fold]
            self.assertEqual(detail['scaler_samples'], 16)
            self.assertAlmostEqual(detail['scaler_mean'][0], np.mean(train))
        self.assertEqual(len({id(p.named_steps['scaler']) for p in result['pipelines']}), 5)
