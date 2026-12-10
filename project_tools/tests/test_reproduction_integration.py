"""Real subprocess orchestration over a test-only copied project."""
import csv
import hashlib
import json
import tempfile
import time
import unittest
from pathlib import Path

from project_tools.tests.reproduction_integration_fixture import make_fixture, run


class ReproductionIntegrationTests(unittest.TestCase):
    @staticmethod
    def source_hashes(root):
        names = ('scripts', 'configs', 'rf_xgb_adjustments', 'stage3_comparison', 'project_tools')
        files = [file for name in names for file in (root / name).rglob('*') if file.is_file()]
        files.extend(root / name for name in ('requirements.txt', '04_entrenamiento_comparacion.ipynb'))
        files.append(root.parent / 'creditcard.csv')
        return {str(file): hashlib.sha256(file.read_bytes()).hexdigest() for file in files}

    def test_full_subprocess_and_completed_reuse(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as second_directory:
            root, env = make_fixture(directory)
            sources = self.source_hashes(root)
            started = time.monotonic()
            completed = run(root, env, '--run-id', 'profesor')
            self.assertEqual(completed.returncode, 0, completed.stdout[-8000:] + completed.stderr[-8000:])
            receipt = json.loads((root / 'artifacts/final_test/holdout_receipt.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['status'], 'completed')
            self.assertTrue(receipt['test_consumed'])
            output = root / 'artifacts/reproduction/profesor'
            selection = json.loads((output / 'selection.json').read_text(encoding='utf-8'))
            self.assertEqual(receipt['protocol'], selection['protocol'])
            self.assertTrue(list(output.glob('worker_audit06_*.json')))
            for name, count in (('cv_cumulative.csv', 22), ('test_06.csv', 3)):
                with (output / name).open(encoding='utf-8', newline='') as stream:
                    self.assertEqual(len(list(csv.DictReader(stream))), count)
            self.assertIn('configuration_started', completed.stdout)
            self.assertIn('final_fit_started', completed.stdout)
            fits = Path(env['REPRO_TEST_FITS']).read_text(encoding='utf-8').splitlines()
            self.assertEqual(len(fits), 113)
            again = run(root, env, '--stage', '06', '--run-id', 'profesor')
            self.assertEqual(again.returncode, 0, again.stdout[-8000:] + again.stderr[-8000:])
            self.assertEqual(len(Path(env['REPRO_TEST_FITS']).read_text(encoding='utf-8').splitlines()), 113)
            refused = run(root, env, '--run-id', 'otro')
            self.assertNotEqual(refused.returncode, 0)
            self.assertNotIn('configuration_started', refused.stdout)
            self.assertEqual(len(Path(env['REPRO_TEST_FITS']).read_text(encoding='utf-8').splitlines()), 113)
            self.assertEqual(self.source_hashes(root), sources)
            other, other_env = make_fixture(second_directory)
            other_sources = self.source_hashes(other)
            for stage in ('prepare', '04', '05', '06'):
                result = run(other, other_env, '--stage', stage, '--run-id', 'profesor')
                self.assertEqual(result.returncode, 0, result.stdout[-8000:] + result.stderr[-8000:])
                if stage == '05':
                    with (other / 'artifacts/reproduction/profesor/cv_cumulative.csv').open(encoding='utf-8', newline='') as stream:
                        self.assertEqual(len(list(csv.DictReader(stream))), 22)
                    self.assertIn('cv_cumulative.csv', result.stdout)
            other_receipt = json.loads((other / 'artifacts/final_test/holdout_receipt.json').read_text(encoding='utf-8'))
            self.assertEqual(other_receipt['status'], 'completed')
            def chosen(value):
                return [{key: model[key] for key in ('config_id', 'algorithm', 'params', 'role')}
                        for model in value['protocol']['models']]
            self.assertEqual(chosen(receipt), chosen(other_receipt))
            self.assertEqual(len(Path(other_env['REPRO_TEST_FITS']).read_text(encoding='utf-8').splitlines()), 113)
            for stage in ('04', '05', '06'):
                repeated = run(other, other_env, '--stage', stage, '--run-id', 'profesor')
                self.assertEqual(repeated.returncode, 0, repeated.stdout[-8000:] + repeated.stderr[-8000:])
            self.assertEqual(len(Path(other_env['REPRO_TEST_FITS']).read_text(encoding='utf-8').splitlines()), 113)
            self.assertEqual(self.source_hashes(other), other_sources)
            print(f'Synthetic subprocess duration: {time.monotonic() - started:.1f}s')

    def test_malformed_receipt_refuses_before_fit(self):
        with tempfile.TemporaryDirectory() as directory:
            root, env = make_fixture(directory)
            receipt = root / 'artifacts/final_test/holdout_receipt.json'
            receipt.parent.mkdir(parents=True)
            receipt.write_text('{malformed', encoding='utf-8')
            result = run(root, env, '--run-id', 'profesor')
            self.assertNotEqual(result.returncode, 0)
            self.assertNotIn('configuration_started', result.stdout)
            self.assertFalse(Path(env['REPRO_TEST_FITS']).exists())
