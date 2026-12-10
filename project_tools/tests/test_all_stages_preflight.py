import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from project_tools.all_stages.preflight import collect_preflight


class PreflightTests(unittest.TestCase):
    def fixture(self, folder):
        root = Path(folder) / 'project with spaces'
        files = {'../creditcard.csv': '', 'artifacts/splits/academic_indices.csv': '',
                 'artifacts/splits/academic_manifest.json': json.dumps({'fold_count': 5}),
                 'artifacts/preparation/preparation_manifest.json': json.dumps({'features': list(range(30))}),
                 'configs/training.json': json.dumps({str(i): {} for i in range(9)}),
                 'rf_xgb_adjustments/configurations.json': json.dumps({str(i): {} for i in range(6)}),
                 'stage3_comparison/registry.py': 'def resolve_configurations(root):\n    return list(range(7))\n',
                 'requirements.txt': '', 'scripts/train_comparison.py': '',
                 'rf_xgb_adjustments/production.py': '', 'stage3_comparison/production.py': ''}
        root.mkdir()
        for name, content in files.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding='utf-8')
        return root

    def test_ready_and_failures_with_mocked_resources(self):
        with tempfile.TemporaryDirectory(prefix='space here ') as folder:
            root = self.fixture(folder)
            before = {str(p): p.read_bytes() for p in Path(folder).rglob('*') if p.is_file()}
            with patch('project_tools.all_stages.preflight.importlib.metadata.version', return_value='1'), \
                 patch('psutil.virtual_memory', return_value=SimpleNamespace(available=4 * 1024**3)), \
                 patch('project_tools.all_stages.preflight.shutil.disk_usage', return_value=SimpleNamespace(free=25 * 1024**3)), \
                 patch.dict(os.environ, {}, clear=True):
                result = collect_preflight(root)
                self.assertTrue(result['ready'], result['errors'])
                self.assertEqual(result['plan']['fits'], 110)
                self.assertEqual(result['plan']['new_runs'], 132)
            after = {str(p): p.read_bytes() for p in Path(folder).rglob('*') if p.is_file()}
            self.assertEqual(before, after)
            (root / 'configs/training.json').write_text('{}', encoding='utf-8')
            with patch('project_tools.all_stages.preflight.importlib.metadata.version', return_value='1'), \
                 patch('psutil.virtual_memory', return_value=SimpleNamespace(available=1)), \
                 patch('project_tools.all_stages.preflight.shutil.disk_usage', return_value=SimpleNamespace(free=1)):
                result = collect_preflight(root, timeout_hours=0)
            message = ' '.join(result['errors'])
            self.assertIn('nine', message.replace('9', 'nine'))
            self.assertIn('memory', message)
            self.assertIn('disk', message)
            self.assertIn('timeout', message)

    def test_missing_inputs_and_invalid_timeout_are_honest_and_read_only(self):
        with tempfile.TemporaryDirectory(prefix='space here ') as folder:
            root = Path(folder) / 'project'
            root.mkdir()
            before = list(Path(folder).rglob('*'))
            with patch.dict(os.environ, {'MLFLOW_RUN_ID': 'secret-value'}):
                result = collect_preflight(root, timeout_hours=float('nan'))
            self.assertFalse(result['ready'])
            self.assertTrue(any('timeout' in e.lower() for e in result['errors']))
            self.assertTrue(any('MLFLOW_RUN_ID' in e for e in result['errors']))
            self.assertNotIn('secret-value', json.dumps(result))
            self.assertEqual(before, list(Path(folder).rglob('*')))
            json.dumps(result, allow_nan=False)
