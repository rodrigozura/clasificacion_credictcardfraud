import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from rf_xgb_adjustments.production import _source_check, audit_saved_results, load_production_inputs


class SourceBatchTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.old, self.new = 'a' * 32, 'b' * 32
        self.original = {'example': 'config'}
        self.provenance = {'source': 'fingerprint'}
        self.refs = ('random_forest_001', 'xgboost_001')
        for batch_id in (self.old, self.new):
            folder = self.root / 'artifacts/training/batches' / batch_id
            folder.mkdir(parents=True)
            runs = {name: {'parent': str(i + 1) * 32,
                           'children': [format(i * 5 + j + 3, '032x') for j in range(5)]}
                    for i, name in enumerate(self.refs)}
            manifest = {'batch_id': batch_id, 'configurations': self.original,
                        'provenance': self.provenance, 'run_ids': runs, 'versions': {}}
            (folder / 'manifest.json').write_text(json.dumps(manifest), encoding='utf8')
            for name in self.refs:
                (folder / (name + '_oof.csv')).write_text('row_index,fold,y_true,y_pred\n0,0,0,0\n', encoding='utf8')
        self.pointer = self.root / 'artifacts/training/latest_comparison.json'
        self.pointer.write_text((self.root / 'artifacts/training/batches' / self.new / 'manifest.json').read_text(), encoding='utf8')
        self.loader = patch.dict(sys.modules, {'train_comparison': types.SimpleNamespace(
            load_inputs=lambda *args: (None, None, self.original, self.provenance))})
        self.loader.start()
        self.addCleanup(self.loader.stop)
        self.configs = patch('rf_xgb_adjustments.production.resolve_configurations', return_value={})
        self.configs.start()
        self.addCleanup(self.configs.stop)

    def test_latest_and_explicit_bindings(self):
        self.assertEqual(load_production_inputs(self.root)['source_batch_id'], self.new)
        self.assertEqual(load_production_inputs(self.root, self.old)['source_batch_id'], self.old)

    def test_snapshot_binds_batch_not_pointer_or_derived_reports(self):
        old_manifest = self.root / 'artifacts/training/batches' / self.old / 'manifest.json'
        self.pointer.write_text(old_manifest.read_text(), encoding='utf8')
        scripts = self.root / 'scripts'
        scripts.mkdir()
        source = scripts / 'train_comparison.py'
        source.write_text('original', encoding='utf8')
        requirements = self.root / 'requirements.txt'
        requirements.write_text('example==1', encoding='utf8')
        report = self.root / 'informe_test.md'
        report.write_text('old', encoding='utf8')
        frozen = load_production_inputs(self.root)
        new_manifest = self.root / 'artifacts/training/batches' / self.new / 'manifest.json'
        self.pointer.write_text(new_manifest.read_text(), encoding='utf8')
        report.write_text('updated', encoding='utf8')
        (self.root / 'new_report.md').write_text('new', encoding='utf8')
        rebound = load_production_inputs(self.root, self.old)
        self.assertEqual(frozen['source_snapshot'], rebound['source_snapshot'])
        self.assertEqual(load_production_inputs(self.root)['source_batch_id'], self.new)
        _source_check(frozen)
        batch = self.root / 'adjustment'
        batch.mkdir()
        with self.assertRaisesRegex(ValueError, 'Manifest or artifact fingerprints differ'):
            audit_saved_results(rebound, {'batch_dir': str(batch), 'batch_id': 'other'}, None)
        for path in (source, requirements, old_manifest,
                     old_manifest.parent / (self.refs[0] + '_oof.csv')):
            original = path.read_bytes()
            path.write_bytes(original + b'\nchanged')
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, 'Source snapshot changed'):
                _source_check(frozen)
            with self.subTest(audit_path=path), self.assertRaisesRegex(ValueError, 'Source snapshot changed'):
                audit_saved_results(frozen, {'batch_dir': str(batch), 'batch_id': 'other'}, None)
            path.write_bytes(original)

    def test_invalid_and_missing_sources_fail(self):
        for value in ('../escape', 'a' * 31, 'g' * 32):
            with self.subTest(value=value), self.assertRaises((ValueError, FileNotFoundError)):
                load_production_inputs(self.root, value)
        self.pointer.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            load_production_inputs(self.root)

    def test_mismatch_missing_reference_and_provenance_fail(self):
        manifest_path = self.root / 'artifacts/training/batches' / self.new / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        for key, value in [('batch_id', self.old), ('provenance', {'source': 'wrong'}), ('run_ids', {})]:
            altered = dict(manifest, **{key: value})
            manifest_path.write_text(json.dumps(altered))
            if key != 'batch_id':
                self.pointer.write_text(json.dumps(altered))
            with self.subTest(key=key), self.assertRaises((ValueError, KeyError, FileNotFoundError)):
                load_production_inputs(self.root)
        manifest_path.write_text(json.dumps(manifest))
        self.pointer.write_text(json.dumps(manifest))
        (manifest_path.parent / (self.refs[0] + '_oof.csv')).unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            load_production_inputs(self.root)
