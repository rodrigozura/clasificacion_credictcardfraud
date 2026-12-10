"""Focused contracts for the development-only comparison."""
import sys
import json
import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from train_comparison import CONFIGURATIONS, build_pipeline, score_predictions, run_comparison
from prepare_features import FEATURES
from academic_split import build_groups
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier


class TrainingComparisonTests(unittest.TestCase):
    def test_confusion_orientation_and_fraud_metrics(self):
        result = score_predictions([0, 0, 1, 1], [0, 1, 0, 1])
        self.assertEqual(result['confusion_matrix'], [[1, 1], [1, 1]])
        for metric in ('accuracy', 'precision', 'recall', 'f1'):
            self.assertEqual(result[metric], 0.5)
        self.assertFalse(result['precision_undefined'])

    def test_no_alerts_marks_precision_undefined(self):
        result = score_predictions([0, 1, 1], [0, 0, 0])
        self.assertEqual(result['confusion_matrix'], [[1, 0], [2, 0]])
        self.assertEqual(result['precision'], 0.0)
        self.assertTrue(result['precision_undefined'])

    def test_registry_and_fresh_pipelines(self):
        self.assertEqual(set(CONFIGURATIONS), {'baseline_001', 'logistic_001', 'tree_001', 'random_forest_001', 'knn_001', 'adaboost_001', 'gradient_boosting_001', 'xgboost_001', 'bart_001'})
        for name in CONFIGURATIONS:
            first, second = build_pipeline(name), build_pipeline(name)
            self.assertIsNot(first, second)
            self.assertIsNot(first.named_steps['scaler'], second.named_steps['scaler'])
            self.assertIsNot(first.named_steps['classifier'], second.named_steps['classifier'])
        with self.assertRaises(ValueError):
            build_pipeline('other')
        tree = build_pipeline('tree_001').named_steps['classifier']
        self.assertIsInstance(tree, DecisionTreeClassifier)
        self.assertEqual(tree.random_state, 42)
        self.assertIsNone(tree.max_depth)
        self.assertNotIn('Class', FEATURES)
        first, second = build_pipeline('tree_001'), build_pipeline('tree_001')
        x = pd.DataFrame([[0.0] * len(FEATURES), [1.0] * len(FEATURES)], columns=FEATURES)
        first.fit(x, [0, 1])
        self.assertTrue(hasattr(first.named_steps['classifier'], 'tree_'))
        self.assertFalse(hasattr(second.named_steps['classifier'], 'tree_'))
        first, second = build_pipeline('random_forest_001'), build_pipeline('random_forest_001')
        forest = first.named_steps['classifier']
        self.assertIsInstance(forest, RandomForestClassifier)
        self.assertEqual((forest.n_estimators, forest.random_state, forest.n_jobs), (100, 42, 2))
        self.assertEqual((forest.criterion, forest.max_features, forest.bootstrap), ('gini', 'sqrt', True))
        self.assertIsNone(forest.max_depth)
        self.assertIsNone(forest.class_weight)
        first.fit(x, [0, 1])
        self.assertEqual(len(forest.estimators_), 100)
        self.assertFalse(hasattr(second.named_steps['classifier'], 'estimators_'))
        first, second = build_pipeline('adaboost_001'), build_pipeline('adaboost_001')
        ada = first.named_steps['classifier']
        self.assertIsInstance(ada, AdaBoostClassifier)
        self.assertEqual((ada.estimator, ada.n_estimators, ada.learning_rate, ada.random_state), (None, 50, 1.0, 42))
        first.fit(x, [0, 1])
        self.assertIsInstance(ada.estimator_, DecisionTreeClassifier)
        self.assertEqual(ada.estimator_.get_params()['max_depth'], 1)
        self.assertTrue(1 <= len(ada.estimators_) <= 50)
        self.assertTrue(all(0 <= tree.get_depth() <= 1 for tree in ada.estimators_))
        self.assertFalse(hasattr(second.named_steps['classifier'], 'estimators_'))
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            run_comparison(None, None, 'unused', {'other': {}}, {})

    def test_remaining_production_presets(self):
        declared = json.loads((Path(__file__).resolve().parents[1] / 'configs/training.json').read_text(encoding='utf-8'))
        self.assertEqual(declared, CONFIGURATIONS)
        for name in ('gradient_boosting_001', 'xgboost_001', 'bart_001'):
            actual = build_pipeline(name).named_steps['classifier'].get_params()
            for key, value in CONFIGURATIONS[name]['params'].items():
                self.assertEqual(actual[key], value)
        self.assertEqual(CONFIGURATIONS['bart_001']['params']['num_mcmc'], 250)
        self.assertEqual(CONFIGURATIONS['bart_001']['params']['general_params']['num_chains'], 4)
        self.assertEqual(CONFIGURATIONS['bart_001']['params']['mean_forest_params']['num_trees'], 200)

    def test_five_fold_training_uses_only_development_and_reuses_folds(self):
        count = 24
        data = pd.DataFrame({name: np.arange(count, dtype=float) + i for i, name in enumerate(FEATURES)})
        data['Class'] = np.arange(count) % 2
        indices = pd.DataFrame({'row_index': np.arange(count),
                                'partition': ['development'] * 20 + ['test'] * 4,
                                'validation_fold': list(np.repeat(np.arange(5), 4)) + [-1] * 4,
                                'group_id': build_groups(data)})
        observed = []
        original_fit, original_predict = StandardScaler.fit, Pipeline.predict

        def tiny_bart(name):
            pipeline = build_pipeline(name)
            if name == 'bart_001':
                pipeline.named_steps['classifier'].set_params(
                    num_burnin=2, num_mcmc=6,
                    general_params={'num_chains': 2, 'num_threads': 2, 'random_seed': 42},
                    mean_forest_params={'num_trees': 5})
            return pipeline

        def recorded_fit(scaler, x, y=None, **kwargs):
            observed.append(('fit', set(x.index)))
            return original_fit(scaler, x, y, **kwargs)

        def recorded_predict(pipeline, x, **kwargs):
            observed.append(('predict', set(x.index)))
            return original_predict(pipeline, x, **kwargs)

        test_root = Path(__file__).resolve().parents[1] / 'artifacts/training/tests'
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root, ignore_cleanup_errors=True) as directory:
            with patch.object(StandardScaler, 'fit', recorded_fit), patch.object(Pipeline, 'predict', recorded_predict), patch('train_comparison.build_pipeline', tiny_bart):
                result = run_comparison(data, indices, Path(directory), CONFIGURATIONS, {'source': 'synthetic'})
            self.assertEqual(len(observed), 2 * 5 * len(CONFIGURATIONS))
            for fold in range(5):
                for offset in range(0, 10 * len(CONFIGURATIONS), 10):
                    train, validation = observed[offset + 2 * fold:offset + 2 * fold + 2]
                    self.assertEqual(train, ('fit', set(range(20)) - set(range(fold * 4, fold * 4 + 4))))
                    self.assertEqual(validation, ('predict', set(range(fold * 4, fold * 4 + 4))))
            for config in CONFIGURATIONS:
                oof = pd.read_csv(result['batch_dir'] / f'{config}_oof.csv')
                self.assertEqual(set(oof.row_index), set(range(20)))
                self.assertFalse(oof.row_index.duplicated().any())
                folds = pd.read_csv(result['batch_dir'] / f'{config}_folds.csv')
                self.assertEqual(folds.train_rows.tolist(), [16] * 5)
                self.assertEqual(folds.validation_rows.tolist(), [4] * 5)
                self.assertEqual(folds.scaler_samples.tolist(), [16] * 5)
            baseline = pd.read_csv(result['batch_dir'] / 'baseline_001_oof.csv')
            logistic = pd.read_csv(result['batch_dir'] / 'logistic_001_oof.csv')
            self.assertEqual(baseline[['row_index', 'fold']].values.tolist(),
                             logistic[['row_index', 'fold']].values.tolist())
            runs = result['tracking'].client.search_runs([result['experiment_id']])
            self.assertEqual(len(runs), 6 * len(CONFIGURATIONS))
            self.assertTrue(all(run.info.status == 'FINISHED' for run in runs))
            parents = [run for run in runs if run.data.tags.get('role') == 'cv_summary']
            children = [run for run in runs if run.data.tags.get('role') == 'cv_fold']
            self.assertEqual((len(parents), len(children)), (len(CONFIGURATIONS), 5 * len(CONFIGURATIONS)))
            for parent in parents:
                matching = [run for run in children if run.data.tags.get('mlflow.parentRunId') == parent.info.run_id]
                self.assertEqual(len(matching), 5)
                self.assertIn('cv_accuracy_mean', parent.data.metrics)
            for child in children:
                self.assertIn('val_accuracy', child.data.metrics)
                parameter = {'logistic': 'classifier__max_iter', 'dummy': 'classifier__constant',
                             'tree': 'classifier__max_depth',
                              'random_forest': 'classifier__n_estimators', 'knn': 'classifier__n_neighbors',
                              'adaboost': 'classifier__n_estimators', 'gradient_boosting': 'classifier__n_estimators',
                              'xgboost': 'classifier__n_estimators', 'bart': 'classifier__num_mcmc'}[child.data.tags['algorithm']]
                self.assertIn(parameter, child.data.params)
                paths = [item.path for item in result['tracking'].client.list_artifacts(child.info.run_id, 'model')]
                self.assertIn('model/pipeline.pkl', paths)
                fold = int(child.data.tags['fold'])
                pipeline_path = result['batch_dir'] / child.data.tags['config_id'] / f'fold_{fold}' / 'pipeline.pkl'
                model = joblib.load(pipeline_path)
                expected_rows = [row for row in range(20) if row // 4 != fold]
                np.testing.assert_allclose(model.named_steps['scaler'].mean_, data.loc[expected_rows, FEATURES].mean())
                if child.data.tags['algorithm'] == 'bart':
                    evidence_path = result['tracking'].client.download_artifacts(child.info.run_id, 'fold_evidence.json')
                    diagnostic = json.loads(Path(evidence_path).read_text(encoding='utf-8'))['bart_diagnostics']
                    self.assertEqual((diagnostic['num_chains'], diagnostic['num_mcmc'], diagnostic['num_samples'], diagnostic['trees']), (2, 6, 12, 5))
                if child.data.tags['algorithm'] in ('bart', 'xgboost'):
                    validation = data.loc[list(range(fold * 4, fold * 4 + 4)), FEATURES]
                    probabilities = model.predict_proba(validation)
                    self.assertEqual(probabilities.shape, (4, 2))
                    self.assertTrue(np.isfinite(probabilities).all())
                    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                    self.assertTrue(set(model.predict(validation)) <= {0, 1})
                if child.data.tags['algorithm'] == 'adaboost':
                    classifier = model.named_steps['classifier']
                    evidence_path = result['tracking'].client.download_artifacts(child.info.run_id, 'fold_evidence.json')
                    evidence = json.loads(Path(evidence_path).read_text(encoding='utf-8'))
                    depths = [tree.get_depth() for tree in classifier.estimators_]
                    self.assertEqual(evidence['resolved_estimator_params'], classifier.estimator_.get_params())
                    self.assertEqual(evidence['resolved_estimator_params']['max_depth'], 1)
                    self.assertEqual(evidence['learned_estimator_count'], len(depths))
                    self.assertTrue(1 <= len(depths) <= 50)
                    self.assertEqual((evidence['learned_depth_min'], evidence['learned_depth_max']), (min(depths), max(depths)))
                    self.assertTrue(0 <= min(depths) <= max(depths) <= 1)
                    self.assertEqual(child.data.params['classifier__estimator'], 'None')

    def test_knn_batched_predictions_match_single_predict_in_order(self):
        from train_comparison import predict_knn_blocks
        rng = np.random.RandomState(42)
        x = pd.DataFrame(rng.normal(size=(320, len(FEATURES))), columns=FEATURES)
        pipeline = build_pipeline('knn_001').fit(x.iloc[:40], np.arange(40) % 2)
        expected = pipeline.predict(x.iloc[40:])
        with patch.object(pipeline, 'predict', wraps=pipeline.predict) as predict:
            actual = predict_knn_blocks(pipeline, x.iloc[40:])
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual([len(call.args[0]) for call in predict.call_args_list], [256, 24])


if __name__ == '__main__':
    unittest.main()
