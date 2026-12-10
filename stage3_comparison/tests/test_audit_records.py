import hashlib
import json
import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

import pandas as pd

from stage3_comparison.audit_records import audit_records
import test_production
from stage3_comparison.production import capture_run_snapshot


class RecordAuditTests(unittest.TestCase):
    setUp = test_production.OrchestrationTests.setUp
    invoke = test_production.OrchestrationTests.invoke

    def test_valid_records(self):
        def validate(root, batch_id):
            batch = root / 'artifacts/stage3_comparison/batches' / batch_id
            manifest_path = batch / 'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            def snapshot():
                return {str(p): (p.stat().st_size, p.stat().st_mtime_ns,
                                  hashlib.sha256(p.read_bytes()).hexdigest())
                        for p in root.rglob('*') if p.is_file()}
            before = snapshot()
            with (patch('stage3_comparison.training.BoundedPredictionPipeline.fit', side_effect=AssertionError('fit')),
                  patch('scripts.mlflow_tracking.LocalTracking', side_effect=AssertionError('client'))):
                result = audit_records(root, batch_id, self.bundle['data'], self.bundle['indices'])
            self.assertEqual(before, snapshot())
            self.assertEqual(len(result['manifest']['run_ids']), 7)
            name = next(iter(manifest['results']))
            oof_path = batch / manifest['results'][name]['oof_path']
            original_oof = oof_path.read_bytes()
            frame = pd.read_csv(oof_path)
            frame.loc[0, 'y_true'] = 1 - frame.loc[0, 'y_true']
            frame.to_csv(oof_path, index=False)
            manifest['artifact_sha256'][manifest['results'][name]['oof_path']] = hashlib.sha256(oof_path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                audit_records(root, batch_id, self.bundle['data'], self.bundle['indices'])
            oof_path.write_bytes(original_oof)
            manifest['artifact_sha256'][manifest['results'][name]['oof_path']] = hashlib.sha256(original_oof).hexdigest()
            manifest['results'][name]['folds'][0]['accuracy'] += 0.1
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                audit_records(root, batch_id, self.bundle['data'], self.bundle['indices'])
            manifest['results'][name]['folds'][0]['accuracy'] -= 0.1
            manifest['results'][name]['models'][0]['sha256'] = '0' * 64
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                audit_records(root, batch_id, self.bundle['data'], self.bundle['indices'])
            manifest['results'][name]['models'][0]['sha256'] = hashlib.sha256(
                (batch / manifest['results'][name]['models'][0]['path']).read_bytes()).hexdigest()
            database = root / 'artifacts/training/mlflow/mlflow.db'
            baseline_path = batch / 'baseline.json'
            baseline = json.loads(baseline_path.read_text())
            baseline['run_snapshot'] = capture_run_snapshot(database)
            baseline_path.write_text(json.dumps(baseline))
            manifest['artifact_sha256']['baseline.json'] = hashlib.sha256(baseline_path.read_bytes()).hexdigest()
            manifest_path.write_text(json.dumps(manifest))
            with closing(sqlite3.connect(database)) as db, db:
                db.execute('UPDATE tags SET value=? WHERE run_uuid=? AND key=?',
                           ('tampered', manifest['run_ids'][name]['parent'], 'batch_id'))
            with self.assertRaisesRegex(ValueError, 'Historical run-linked rows changed'):
                audit_records(root, batch_id, self.bundle['data'], self.bundle['indices'])
        self.invoke(validate)
