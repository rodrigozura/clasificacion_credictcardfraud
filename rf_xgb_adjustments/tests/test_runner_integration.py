"""Synthetic runner integration: no production data, process, or tracking writes."""
import base64
import json
import sqlite3
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import nbformat

from rf_xgb_adjustments import execute
from rf_xgb_adjustments.configurations import resolve_configurations
from rf_xgb_adjustments.production import run_adjustments
from rf_xgb_adjustments.tests.test_tracking import fixture
from rf_xgb_adjustments.training import fit_development_folds
from scripts.mlflow_tracking import LocalTracking

ROOT = Path(__file__).resolve().parents[2]


class RunnerIntegration(unittest.TestCase):
    def test_synthetic_worker_publishes_then_readonly_audits(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        output = root / 'output'
        notebook_path = root / 'synthetic.ipynb'
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell('print("synthetic")')])
        nbformat.write(nb, notebook_path)
        data, indices, _ = fixture()
        original = json.loads((ROOT / 'configs/training.json').read_text(encoding='utf-8'))
        original['random_forest_001']['params']['n_estimators'] = 2
        original['xgboost_001']['params']['n_estimators'] = 2
        configs = resolve_configurations(original)
        references = {}
        for family, name in [('random_forest_001', 'rf_original_001'), ('xgboost_001', 'xgb_original_001')]:
            path = root / (family + '.csv')
            fit_development_folds(data, indices, configs[name])['oof'].to_csv(path, index=False)
            references[family] = str(path)
        tracker = LocalTracking(root / 'tracker')
        self.addCleanup(tracker.client._tracking_client.store.engine.dispose)
        bundle = {'root': str(root), 'data': data, 'indices': indices, 'configurations': configs,
                  'references': references, 'provenance': {}, 'source_snapshot': {},
                  'reference_runs': {}, 'versions': {}, 'source_batch_id': 'b' * 32}
        old_pointer = ROOT / 'artifacts/training/latest_comparison.json'
        old_bytes = old_pointer.read_bytes()

        class SyntheticNotebookClient:
            kc = None

            def __init__(self, notebook, **kwargs):
                self.notebook = notebook

            def execute(self):
                manifest = run_adjustments(bundle, output_root=output, tracker=tracker, publish_latest=False)
                cell = self.notebook.cells[0]
                cell.execution_count = 1
                batch = Path(manifest['batch_dir'])
                cell.outputs = [nbformat.v4.new_output('display_data', data={'image/png':
                                base64.b64encode((batch / f'{name}_oof_confusion.png').read_bytes()).decode('ascii')})
                                for name in configs]

        manager = SimpleNamespace(has_kernel=False)
        with patch.object(execute, 'ROOT', root), patch.object(execute, 'OUTPUT', output), \
             patch.object(execute, 'NOTEBOOK', notebook_path), \
             patch.object(execute, 'PYTHON', Path(sys.executable).resolve()), \
             patch.object(execute, 'load_production_inputs', return_value=bundle), \
             patch.object(execute, 'KernelManager', return_value=manager), \
             patch.object(execute, 'NotebookClient', SyntheticNotebookClient), \
             patch.object(execute, 'client_for', return_value=tracker.client):
            execute.worker()
            pointer = output / 'latest_comparison.json'
            self.assertTrue(pointer.is_file())
            pointer_bytes = pointer.read_bytes()
            manifest = json.loads(pointer_bytes)
            self.assertEqual(len(manifest['run_ids']), 6)
            self.assertEqual(sum(len(run['children']) for run in manifest['run_ids'].values()), 30)
            self.assertTrue((Path(manifest['batch_dir']) / 'notebook_proof.json').is_file())
            database = sqlite3.connect(f"file:{(root / 'tracker/mlflow.db').as_posix()}?mode=ro", uri=True)
            runs_before = database.execute('select count(*) from runs').fetchone()[0]
            with patch('sklearn.pipeline.Pipeline.fit', side_effect=AssertionError('fit during audit')), \
                 patch('mlflow.start_run', side_effect=AssertionError('run during audit')), \
                 patch.object(execute.subprocess, 'Popen', side_effect=AssertionError('spawn during audit')), \
                 patch.object(execute, 'guarded', side_effect=AssertionError('spawn during audit')):
                execute.check_only()
            self.assertEqual(database.execute('select count(*) from runs').fetchone()[0], runs_before)
            database.close()
            self.assertEqual(pointer.read_bytes(), pointer_bytes)
            self.assertEqual(old_pointer.read_bytes(), old_bytes)
            changed = nbformat.read(notebook_path, as_version=4)
            changed.cells[0].source = 'print("changed")'
            nbformat.write(changed, notebook_path)
            with self.assertRaisesRegex(ValueError, 'proof'):
                execute.check_only()
            self.assertEqual(pointer.read_bytes(), pointer_bytes)


class GuardTests(unittest.TestCase):
    def test_normal_worker_and_owned_memory_limit(self):
        for exceed in (False, True):
            with self.subTest(exceed=exceed):
                temp = tempfile.TemporaryDirectory()
                self.addCleanup(temp.cleanup)
                output = Path(temp.name) / 'output'
                child = Mock()
                child.is_running.return_value = True
                child.memory_info.return_value.rss = 11 * 1024**3 if exceed else 1
                root = Mock()
                root.children.return_value = [child]
                root.is_running.return_value = True
                root.memory_info.return_value.rss = 1
                process = Mock(pid=12345, returncode=0)
                process.poll.side_effect = [None, 0]
                process.wait.return_value = 0
                with patch.object(execute, 'OUTPUT', output), \
                     patch.object(execute, 'PYTHON', Path(sys.executable).resolve()), \
                     patch.object(execute.subprocess, 'Popen', return_value=process) as popen, \
                     patch.object(execute.psutil, 'Process', return_value=root) as lookup, \
                     patch.object(execute.psutil, 'virtual_memory', return_value=SimpleNamespace(available=4*1024**3)), \
                     patch.object(execute.psutil, 'disk_usage', return_value=SimpleNamespace(free=21*1024**3)), \
                     patch.object(execute.psutil, 'wait_procs', return_value=([], [child])), \
                     patch.object(execute.time, 'sleep'):
                    if exceed:
                        with self.assertRaises(SystemExit):
                            execute.guarded()
                        root.terminate.assert_called_once()
                        child.terminate.assert_called_once()
                        child.kill.assert_called_once()
                    else:
                        execute.guarded()
                        root.terminate.assert_not_called()
                        child.terminate.assert_not_called()
                    lookup.assert_called_once_with(12345)
                    self.assertEqual(popen.call_args.args[0][-1], '--worker')
                    records = list(output.glob('guard_*.json'))
                    self.assertEqual(len(records), 1)
                    record = json.loads(records[0].read_text(encoding='utf-8'))
                    self.assertEqual(record['root_pid'], 12345)
                    self.assertEqual(record['reason'], 'owned RSS exceeds 10 GiB' if exceed else None)
