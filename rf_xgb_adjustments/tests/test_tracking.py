import unittest
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from rf_xgb_adjustments.training import FEATURES, build_pipeline, fit_development_folds
from scripts.mlflow_tracking import LocalTracking

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    data = pd.DataFrame({feature: np.arange(25, dtype=float) for feature in FEATURES})
    data['Class'] = np.arange(25) % 2
    indices = pd.DataFrame({'row_index': np.arange(25), 'partition': ['development'] * 20 + ['test'] * 5,
                            'validation_fold': [i % 5 for i in range(20)] + [-1] * 5})
    config = {'algorithm': 'random_forest', 'params': {'n_estimators': 2, 'random_state': 42},
              'source_config_id': 'random_forest_001'}
    return data, indices, config


class TrackingTests(unittest.TestCase):
    def test_callbacks_wrap_fit_and_sink(self):
        data, indices, config = fixture()
        active, seen = [], []

        @contextmanager
        def context(fold):
            active.append(fold)
            try:
                yield fold
            finally:
                active.pop()

        def factory(spec):
            pipeline = build_pipeline(spec)
            fit = pipeline.fit
            def checked_fit(*args, **kwargs):
                self.assertTrue(active)
                return fit(*args, **kwargs)
            pipeline.fit = checked_fit
            return pipeline

        def sink(pipeline, info, part, run):
            self.assertEqual(active, [run])
            self.assertEqual(info['fold'], run)
            seen.append(run)

        result = fit_development_folds(data, indices, config, factory, fold_context=context,
                                       fold_sink=sink, retain_pipelines=False)
        self.assertEqual(seen, list(range(5)))
        self.assertEqual(result['pipelines'], [])

    def test_one_configuration_real_local_tracking(self):
        from rf_xgb_adjustments.tracking import record_configuration
        data, indices, config = fixture()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        tracker = LocalTracking(root / 'tracker')
        self.addCleanup(tracker.client._tracking_client.store.engine.dispose)
        result = record_configuration(data, indices, 'rf_test', config, root / 'batch', tracker,
                                      {}, {'versions': {'test': 'synthetic'}, 'source_batch_id': '28e3a0623b1e48d6b258e16a8f877c50'})
        runs = tracker.client.search_runs([tracker.experiment_id])
        self.assertEqual(len(runs), 6)
        self.assertEqual(len(result['runs']['children']), 5)
        self.assertEqual(set(result['oof'].row_index), set(range(20)))
        for run in runs:
            self.assertEqual(run.data.tags['comparison_scope'], 'rf_xgb_adjustments')
            self.assertEqual(run.data.tags['source_batch_id'], '28e3a0623b1e48d6b258e16a8f877c50')
            self.assertEqual(run.data.tags['source_config_id'], 'random_forest_001')
            self.assertIn(run.data.tags['role'], ('cv_summary', 'cv_fold'))
            if run.data.tags['role'] == 'cv_fold':
                self.assertEqual(run.data.tags['mlflow.parentRunId'], result['runs']['parent'])
                self.assertTrue({'val_accuracy', 'val_precision', 'val_recall', 'val_f1',
                                 'fit_seconds', 'prediction_seconds'} <= set(run.data.metrics))
                self.assertTrue({'fold_evidence.json', 'confusion_matrix.png', 'model'} <=
                                {item.path for item in tracker.client.list_artifacts(run.info.run_id)})
            else:
                self.assertEqual(run.info.run_id, result['runs']['parent'])
                self.assertEqual(len([key for key in run.data.metrics if key.startswith('cv_')]), 8)
        for fold in range(5):
            path = root / 'batch' / 'rf_test' / f'fold_{fold}'
            pipeline = joblib.load(path / 'pipeline.pkl')
            self.assertEqual(pipeline.named_steps['scaler'].n_samples_seen_, 16)
            self.assertTrue((path / 'confusion_matrix.png').exists())
            self.assertEqual(result['evidence'][fold]['child_run_id'], result['runs']['children'][fold])
        for suffix in ('folds.csv', 'oof.csv', 'oof_confusion.png'):
            self.assertTrue((root / 'batch' / f'rf_test_{suffix}').exists())


if __name__ == '__main__':
    unittest.main()
