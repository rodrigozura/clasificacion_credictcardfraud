"""Integration contracts against an isolated SQLite tracking store."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))

from mlflow_tracking import LocalTracking


class LocalTrackingTests(unittest.TestCase):
    def test_ambient_run_id_is_rejected(self):
        with patch.dict('os.environ', {'MLFLOW_RUN_ID': 'do-not-resume'}):
            with self.assertRaisesRegex(RuntimeError, 'ambient'):
                LocalTracking(Path('unused'))

    def test_local_nested_runs_are_persisted(self):
        test_root = Path(__file__).resolve().parents[1] / 'artifacts/training/tests'
        test_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=test_root, ignore_cleanup_errors=True) as directory:
            tracking = LocalTracking(Path(directory))
            with tracking.parent('batch', 'baseline_001', 'dummy') as parent:
                tracking.log_params({'classifier__constant': 0})
                tracking.log_metrics({'cv_accuracy_mean': 0.9})
                with tracking.child('batch', 'baseline_001', 'dummy', 0) as child:
                    tracking.log_metrics({'val_accuracy': 0.9})
                    tracking.log_dict({'matrix': [[9, 0], [1, 0]]}, 'matrix.json')
            client = tracking.client
            parent_run = client.get_run(parent.info.run_id)
            child_run = client.get_run(child.info.run_id)
            self.assertEqual(parent_run.info.status, 'FINISHED')
            self.assertEqual(child_run.info.status, 'FINISHED')
            self.assertEqual(child_run.data.tags['mlflow.parentRunId'], parent.info.run_id)
            self.assertEqual(parent_run.data.params['classifier__constant'], '0')
            self.assertEqual(child_run.data.metrics['val_accuracy'], 0.9)
            self.assertIn('matrix.json', [item.path for item in client.list_artifacts(child.info.run_id)])
            self.assertTrue(tracking.uri.startswith('sqlite:///'))
            self.assertEqual(LocalTracking(Path(directory)).experiment_id, tracking.experiment_id)


if __name__ == '__main__':
    unittest.main()
