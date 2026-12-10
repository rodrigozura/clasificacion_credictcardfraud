import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

import joblib
import pandas as pd

from scripts.mlflow_tracking import LocalTracking
from stage3_comparison.registry import resolve_configurations
from stage3_comparison.tracking import record_configuration
from test_training import synthetic_data


ROOT = Path(__file__).resolve().parents[2]


class TrackingTests(unittest.TestCase):
    def test_one_configuration_creates_nested_runs_and_saved_fold_models(self):
        data, indices = synthetic_data()
        config = resolve_configurations(ROOT)['tree_depth10_003']
        with ExitStack() as stack:
            temp = stack.enter_context(tempfile.TemporaryDirectory())
            root = Path(temp)
            tracker = LocalTracking(root / 'tracking')
            stack.callback(tracker.client._tracking_client.store.engine.dispose)
            batch = root / 'batches' / ('a' * 32)
            result = record_configuration(data, indices, 'tree_depth10_003', config,
                                          batch, tracker, {'source_batch_id': 'source'})
            self.assertEqual(len(result['runs']['children']), 5)
            parent = tracker.client.get_run(result['runs']['parent'])
            self.assertEqual(parent.info.status, 'FINISHED')
            self.assertEqual(parent.data.tags['logical_stage'], '003')
            self.assertEqual(parent.data.tags['comparison_scope'], 'stage3_comparison')
            oof = pd.read_csv(batch / 'tree_depth10_003_oof.csv')
            self.assertEqual(set(oof.row_index), set(range(50)))
            for fold, child_id in enumerate(result['runs']['children']):
                child = tracker.client.get_run(child_id)
                self.assertEqual(child.info.status, 'FINISHED')
                self.assertEqual(child.data.tags['mlflow.parentRunId'], parent.info.run_id)
                model = batch / 'tree_depth10_003' / f'fold_{fold}' / 'pipeline.pkl'
                self.assertEqual(joblib.load(model).named_steps['scaler'].n_samples_seen_, 40)


if __name__ == '__main__':
    unittest.main()
