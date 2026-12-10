import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from project_tools.reproduction.preflight import collect_preflight
from project_tools.reproduction.prepare import HELPERS, prepare, prerequisite_status


class PrepareTests(unittest.TestCase):
    def test_build_and_verified_reuse(self):
        import hashlib
        import json
        import pandas as pd
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'repo'
            root.mkdir()
            for name in HELPERS:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('synthetic helper')
            rows = []
            for i in range(200):
                rows.append({'Time': i, **{f'V{j}': i + j for j in range(1, 29)},
                             'Amount': i, 'Class': i % 2})
            source = root.parent / 'creditcard.csv'
            pd.DataFrame(rows).to_csv(source, index=False)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch('project_tools.reproduction.prepare.EXPECTED_CSV_SHA256', digest):
                first = prepare(root)
                self.assertEqual(first['status'], 'absent')
                second = prepare(root)
                self.assertEqual(second['status'], 'existing')
                self.assertEqual(first['hashes'], second['hashes'])
                index = root / 'artifacts/splits/academic_indices.csv'
                index.write_bytes(index.read_bytes().replace(b'\n', b'\r\n'))
                split_path = root / 'artifacts/splits/academic_manifest.json'
                split = json.loads(split_path.read_text(encoding='utf-8'))
                split['index_sha256'] = hashlib.sha256(index.read_bytes()).hexdigest()
                split_path.write_text(json.dumps(split), encoding='utf-8')
                path = root / 'artifacts/preparation/preparation_manifest.json'
                prep = json.loads(path.read_text(encoding='utf-8'))
                prep['split_index_sha256'] = split['index_sha256']
                prep['split_manifest_sha256'] = hashlib.sha256(split_path.read_bytes()).hexdigest()
                path.write_text(json.dumps(prep), encoding='utf-8')
                self.assertEqual(prepare(root)['status'], 'existing')
                path.write_text(path.read_text().replace('StandardScaler', 'TamperedScaler'))
                with self.assertRaises(ValueError):
                    prepare(root)

    def test_cli_preparation_and_reuse_in_temporary_root(self):
        import hashlib
        import pandas as pd
        from project_tools import reproduce
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'repo'
            root.mkdir()
            for name in HELPERS:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text('helper')
            rows = [{'Time': i, **{f'V{j}': i + j for j in range(1, 29)},
                     'Amount': i, 'Class': i % 2} for i in range(200)]
            source = root.parent / 'creditcard.csv'
            pd.DataFrame(rows).to_csv(source, index=False)
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with (patch.object(reproduce, '__file__', str(root / 'project_tools/reproduce.py')),
                  patch.object(reproduce, 'source_snapshot', return_value={'source': 'a' * 64}),
                  patch.object(reproduce, 'collect_preflight', return_value={'ready': True, 'errors': []}),
                  patch('project_tools.reproduction.prepare.EXPECTED_CSV_SHA256', digest)):
                self.assertEqual(reproduce.main(['--stage', 'prepare', '--run-id', 'profesor']), 0)
                self.assertEqual(reproduce.main(['--stage', 'prepare', '--run-id', 'profesor']), 0)
                self.assertEqual(reproduce.main(['--stage', '04', '--run-id', 'profesor']), 1)

    def test_partial_prerequisites_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'artifacts/splits/academic_indices.csv'
            path.parent.mkdir(parents=True)
            path.write_text('partial')
            with self.assertRaises(ValueError):
                prerequisite_status(root)

    def test_wrong_csv_is_not_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'repo'
            root.mkdir()
            (root.parent / 'creditcard.csv').write_text('wrong csv')
            with self.assertRaises(ValueError):
                prepare(root)
            self.assertFalse((root / 'artifacts').exists())

    def test_preflight_is_read_only_and_blocks_missing_csv_and_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            receipt = root / 'artifacts/final_test/holdout_receipt.json'
            receipt.parent.mkdir(parents=True)
            receipt.write_text('{broken')
            before = sorted(str(p.relative_to(root)) for p in root.rglob('*'))
            with patch('project_tools.reproduction.preflight.find_spec', return_value=None):
                result = collect_preflight(root)
            self.assertFalse(result['ready'])
            self.assertTrue(any('receipt' in e.lower() for e in result['errors']))
            self.assertTrue(any('csv' in e.lower() for e in result['errors']))
            self.assertTrue(any('package' in e.lower() for e in result['errors']))
            self.assertEqual(before, sorted(str(p.relative_to(root)) for p in root.rglob('*')))
