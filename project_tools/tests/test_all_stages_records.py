"""Fail-closed boundary checks for the unfinished records auditor."""
import tempfile
import unittest
import json
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path

from project_tools.all_stages.contracts import InvocationPaths
from project_tools.all_stages.audit_records import audit_stage_records


class RecordsAuditBoundaryTests(unittest.TestCase):
    def test_incomplete_auditor_cannot_report_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
            with self.assertRaises(ValueError):
                audit_stage_records(root, paths, {})

    def test_composes_validators_and_returns_json_proof(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
            batch = paths.stage_root('001') / 'batches' / ('b' * 32)
            batch.mkdir(parents=True)
            tracker_root = paths.stage_root('001') / 'mlflow'
            tracker = SimpleNamespace(uri='sqlite:///' + (tracker_root / 'mlflow.db').as_posix(),
                                      artifact_root=tracker_root / 'artifacts')
            manifest = {'batch_id': 'b' * 32, 'batch_dir': str(batch),
                        'tracking_uri': tracker.uri, 'run_ids': {}, 'configurations': {}}
            (batch / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            result = {'stage': '001', 'invocation_id': paths.invocation_id, 'batch_id': 'b' * 32,
                      'batch_dir': batch, 'manifest_path': batch / 'manifest.json', 'manifest': manifest,
                      'tracking': tracker, 'tracking_uri': tracker.uri, 'run_ids': {},
                      'context': {'invocation_source_sha256': {'source': 'hash'}}}
            calls = []
            metrics = {'rows': [{'Stage': '001'}], 'configurations': {}}
            tracking = {'run_snapshot': {'run_ids': ['run']}, 'run_count': 1, 'run_ids': ['run']}
            models = {'models_verified': 5, 'total_validation_predictions_replayed': 12,
                      'bart_sampled_predictions': 2, 'bart_sampling_limit_per_class_per_fold': 64,
                      'bart_convergence_verified': False, 'model_sha256': {}}
            with patch('project_tools.all_stages.audit_records.verify_sources', side_effect=lambda x: calls.append('sources')), \
                 patch('project_tools.all_stages.audit_records.validate_metrics', side_effect=lambda x: calls.append('metrics') or metrics), \
                 patch('project_tools.all_stages.audit_records.validate_tracking', side_effect=lambda *x: calls.append('tracking') or tracking), \
                 patch('project_tools.all_stages.audit_records.validate_models', side_effect=lambda *x: calls.append('models') or models):
                proof = audit_stage_records(root, paths, result)
            self.assertEqual(calls, ['sources', 'metrics', 'tracking', 'models', 'sources'])
            self.assertEqual(proof['rows'], metrics['rows'])
            self.assertEqual(proof['run_snapshot'], tracking['run_snapshot'])
            self.assertEqual(proof['models_verified'], 5)
            json.dumps(proof, allow_nan=False)
            with patch('project_tools.all_stages.audit_records.verify_sources'), \
                 patch('project_tools.all_stages.audit_records.validate_metrics', side_effect=ValueError('bad metrics')), \
                 patch('project_tools.all_stages.audit_records.validate_tracking') as tracking_mock, \
                 patch('project_tools.all_stages.audit_records.validate_models') as models_mock:
                with self.assertRaisesRegex(ValueError, 'bad metrics'):
                    audit_stage_records(root, paths, result)
                tracking_mock.assert_not_called()
                models_mock.assert_not_called()
            (batch / 'manifest.json').write_text('{}', encoding='utf-8')
            with patch('project_tools.all_stages.audit_records.verify_sources'):
                with self.assertRaisesRegex(ValueError, 'Manifest changed'):
                    audit_stage_records(root, paths, result)
