import sqlite3
import builtins
import json
import shutil
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from stage3_comparison.production import capture_run_snapshot, verify_run_snapshot, run_stage3
from scripts.mlflow_tracking import LocalTracking
from test_training import synthetic_data

ROOT = Path(__file__).resolve().parents[2]


class OrchestrationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ('configs/training.json', 'rf_xgb_adjustments/configurations.json'):
            target = self.root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        tracker = LocalTracking(self.root / 'artifacts/training/mlflow')
        tracker.client._tracking_client.store.engine.dispose()
        data, indices = synthetic_data()
        self.bundle = {'data': data, 'indices': indices, 'source_batch_id': '28e3a0623b1e48d6b258e16a8f877c50',
                       'provenance': {}, 'versions': {}, 'reference_runs': {}, 'source_snapshot': {},
                       'historical_provenance': {'runner': 'old'}, 'historical_versions': {},
                       'provenance_differences': {'runner': {'historical': 'old', 'current': None}},
                       'version_differences': {}, 'current_source_identity': {},
                       'fold_training_row_sha256': {}}

    def invoke(self, validator):
        with patch('stage3_comparison.inputs.load_stage3_inputs', return_value=self.bundle):
            return run_stage3(self.root, validator=validator, expected_baseline=0, publish=True)

    def validate(self, root, batch_id):
        batch = root / 'artifacts/stage3_comparison/batches' / batch_id
        manifest = json.loads((batch / 'manifest.json').read_text())
        self.assertEqual(manifest['historical_provenance'], self.bundle['historical_provenance'])
        self.assertEqual(manifest['source_snapshot'], self.bundle['source_snapshot'])
        self.assertEqual(len(manifest['run_ids']), 7)
        self.assertEqual(sum(len(v['children']) for v in manifest['run_ids'].values()), 35)
        self.assertEqual(len(list(batch.glob('*/fold_*/pipeline.pkl'))), 35)
        self.assertEqual(len(manifest['results']), 7)
        self.assertTrue((batch / 'comparison.csv').is_file())
        with closing(sqlite3.connect(root / 'artifacts/training/mlflow/mlflow.db')) as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM runs').fetchone()[0], 42)
            for config, ids in manifest['run_ids'].items():
                self.assertTrue(config.endswith('_003'))
                for run_id in [ids['parent'], *ids['children']]:
                    tags = dict(db.execute('SELECT key, value FROM tags WHERE run_uuid=?', (run_id,)))
                    self.assertEqual(tags['comparison_scope'], 'stage3_comparison')
                    self.assertEqual(tags['logical_stage'], '003')
                    self.assertEqual(tags['config_id'], config)
        self.assertFalse((root / 'artifacts/stage3_comparison/latest_comparison.json').exists())

    def test_runs_and_publishes_only_after_validation(self):
        manifest = self.invoke(self.validate)
        pointer = self.root / 'artifacts/stage3_comparison/latest_comparison.json'
        self.assertEqual(json.loads(pointer.read_text())['batch_id'], manifest['batch_id'])

    def test_audited_worker_result_does_not_publish(self):
        with patch('stage3_comparison.inputs.load_stage3_inputs', return_value=self.bundle):
            manifest = run_stage3(self.root, validator=self.validate, expected_baseline=0, publish=False)
        self.assertTrue((self.root / 'artifacts/stage3_comparison/batches' / manifest['batch_id'] / 'manifest.json').exists())
        self.assertFalse((self.root / 'artifacts/stage3_comparison/latest_comparison.json').exists())

    def test_publication_rejects_marker_identity_mismatch(self):
        from stage3_comparison.production import publish_validated_batch
        batch_id = 'a' * 32
        batch = self.root / 'artifacts/stage3_comparison/batches' / batch_id
        batch.mkdir(parents=True)
        (batch / 'manifest.json').write_text('{}')
        marker = self.root / 'marker.json'
        marker.write_text(json.dumps({'batch_id': batch_id, 'manifest_sha256': 'wrong'}))
        with self.assertRaisesRegex(ValueError, 'identity'):
            publish_validated_batch(self.root, marker)
        self.assertFalse((self.root / 'artifacts/stage3_comparison/latest_comparison.json').exists())

    def test_failed_validation_retains_batch_without_pointer(self):
        def reject(root, batch_id):
            self.validate(root, batch_id)
            raise ValueError('audit failed')
        with self.assertRaisesRegex(ValueError, 'audit failed'):
            self.invoke(reject)
        self.assertEqual(len(list((self.root / 'artifacts/stage3_comparison/batches').glob('*/manifest.json'))), 1)
        self.assertFalse((self.root / 'artifacts/stage3_comparison/latest_comparison.json').exists())

    def test_missing_default_auditor_refuses_before_batch_creation(self):
        original_import = builtins.__import__
        def missing(name, *args, **kwargs):
            if name == 'stage3_comparison.audit':
                raise ModuleNotFoundError(name)
            return original_import(name, *args, **kwargs)
        with patch('builtins.__import__', side_effect=missing):
            with self.assertRaises(ModuleNotFoundError):
                run_stage3(self.root, expected_baseline=0)
        self.assertFalse((self.root / 'artifacts/stage3_comparison').exists())


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.database = Path(self.temp.name) / 'mlflow.db'
        with closing(sqlite3.connect(self.database)) as db, db:
            db.executescript('''
                CREATE TABLE runs (run_uuid TEXT PRIMARY KEY, status TEXT, artifact_uri TEXT);
                CREATE TABLE params (run_uuid TEXT, key TEXT, value TEXT);
                CREATE TABLE tags (run_uuid TEXT, key TEXT, value TEXT);
                CREATE TABLE metrics (run_uuid TEXT, key TEXT, value REAL, step INTEGER);
                CREATE TABLE latest_metrics (run_uuid TEXT, key TEXT, value REAL);
                INSERT INTO runs VALUES ('old', 'RUNNING', 'file:///old');
                INSERT INTO params VALUES ('old', 'depth', '3');
                INSERT INTO tags VALUES ('old', 'name', 'historic');
                INSERT INTO metrics VALUES ('old', 'f1', 0.5, 0);
                INSERT INTO latest_metrics VALUES ('old', 'f1', 0.5);
            ''')

    def test_baseline_detects_mutations_and_allows_new_run_rows(self):
        before = capture_run_snapshot(self.database)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("INSERT INTO runs VALUES ('new', 'FINISHED', 'file:///new')")
            db.execute("INSERT INTO metrics VALUES ('new', 'f1', 0.8, 0)")
        verify_run_snapshot(self.database, before)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("UPDATE metrics SET value=0.7 WHERE run_uuid='old'")
        with self.assertRaises(ValueError):
            verify_run_snapshot(self.database, before)

    def test_added_old_row_or_deleted_old_run_is_detected(self):
        before = capture_run_snapshot(self.database)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("INSERT INTO tags VALUES ('old', 'extra', 'changed')")
        with self.assertRaises(ValueError):
            verify_run_snapshot(self.database, before)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("DELETE FROM runs WHERE run_uuid='old'")
        with self.assertRaises(ValueError):
            verify_run_snapshot(self.database, before)

    def test_read_only_rejects_missing_database(self):
        missing = Path(self.temp.name) / 'absent.db'
        with self.assertRaises(sqlite3.OperationalError):
            capture_run_snapshot(missing)
        self.assertFalse(missing.exists())

    def test_duplicate_metric_history_is_not_collapsed(self):
        before = capture_run_snapshot(self.database)
        with closing(sqlite3.connect(self.database)) as db, db:
            db.execute("INSERT INTO metrics VALUES ('old', 'f1', 0.5, 0)")
        with self.assertRaises(ValueError):
            verify_run_snapshot(self.database, before)
