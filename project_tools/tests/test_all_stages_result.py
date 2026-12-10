import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from project_tools.all_stages.validate_result import validate_result
from project_tools.all_stages.contracts import InvocationPaths
from stage3_comparison.production import capture_run_snapshot


class ResultTests(unittest.TestCase):
    def test_failed_guard_is_rejected_before_reading_marker(self):
        with self.assertRaises(ValueError):
            validate_result({'guard': {'reason': 'failed'}})

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name).resolve()
        self.paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
        self.paths.root.mkdir(parents=True)
        self.write(self.paths.root / 'owner.json', {'root': str(root), 'invocation_id': self.paths.invocation_id,
                                                    'nonce': 'secret', 'parent_pid': 1})
        self.source = root / 'source.txt'
        self.source.write_text('source', encoding='utf-8')
        database = self.paths.stage_root('001') / 'mlflow' / 'mlflow.db'
        database.parent.mkdir(parents=True)
        self.connection = sqlite3.connect(database)
        self.addCleanup(self.connection.close)
        self.connection.execute('CREATE TABLE runs (run_uuid TEXT, status TEXT)')
        self.connection.execute('CREATE TABLE tags (run_uuid TEXT, key TEXT, value TEXT)')
        self.events, self.bindings, self.rows = [], [], []
        counter = 0
        for stage, size in [('001', 9), ('002', 6), ('003', 7)]:
            batch_id = stage[-1] * 32
            batch = self.paths.stage_root(stage) / 'batches' / batch_id
            batch.mkdir(parents=True)
            runs, hashes, rows, ids = {}, {}, [], []
            for n in range(size):
                config = f'config_{stage}_{n}'
                run_ids = [f'{counter + i:032x}' for i in range(6)]
                counter += 6
                ids.extend(run_ids)
                runs[config] = {'parent': run_ids[0], 'children': run_ids[1:]}
                for run_id in run_ids:
                    self.connection.execute('INSERT INTO runs VALUES (?, ?)', (run_id, 'FINISHED'))
                    self.connection.execute('INSERT INTO tags VALUES (?, ?, ?)', (run_id, 'stage', stage))
                hashes[config] = []
                for fold in range(5):
                    path = batch / config / f'fold_{fold}' / 'pipeline.pkl'
                    path.parent.mkdir(parents=True)
                    path.write_bytes(f'{config}:{fold}'.encode())
                    hashes[config].append(self.hash(path))
                rows.append({'Stage': stage, 'Algorithm': 'fake', 'CanonicalConfigID': config,
                             'DisplayConfigID': config, 'BatchID': batch_id,
                             'Recall': .5, 'Precision': .5, 'F1': .5, 'Accuracy': .5})
            self.connection.commit()
            manifest = {'batch_id': batch_id, 'run_ids': runs,
                        'configurations': {config: {} for config in runs}}
            manifest_path = batch / 'manifest.json'
            self.write(manifest_path, manifest)
            proof = {'stage': stage, 'invocation_id': self.paths.invocation_id, 'batch_id': batch_id,
                     'manifest_sha256': self.hash(manifest_path), 'rows': rows,
                     'run_snapshot': capture_run_snapshot(database), 'run_count': len(ids), 'run_ids': ids,
                     'models_verified': size * 5, 'model_sha256': hashes,
                     'total_validation_predictions_replayed': 100, 'bart_sampled_predictions': 10,
                     'bart_sampling_limit_per_class_per_fold': 64, 'bart_convergence_verified': False}
            proof_path = batch / 'proof.json'
            self.write(proof_path, proof)
            binding = {'stage': stage, 'batch_id': batch_id, 'manifest_sha256': self.hash(manifest_path),
                       'proof_path': str(proof_path), 'proof_sha256': self.hash(proof_path), 'row_count': size}
            self.bindings.append(binding)
            self.events.append(dict(binding, event='stage_completed', invocation_id=self.paths.invocation_id))
            self.rows.extend(rows)
        self.marker_path = self.paths.root / 'worker_result.json'
        self.marker = {'status': 'audited', 'invocation_id': self.paths.invocation_id, 'nonce': 'secret',
                       'private_store_URI': 'sqlite:///' + database.as_posix(), 'stages': self.bindings,
                       'rows': self.rows, 'unique_run_ids': 132, 'models_verified': 110,
                       'source_snapshot': {str(self.source): self.hash(self.source)},
                       'bart_sample_coverage': {'sampled_predictions': 10, 'limit_per_class_per_fold': 64,
                                                'convergence_verified': False}}
        self.write(self.marker_path, self.marker)
        self.context = {'paths': self.paths, 'result_path': self.marker_path, 'nonce': 'secret',
                        'guard': {'reason': None, 'exit_code': 0, 'cleanup_errors': [],
                                  'completed_events': self.events, 'supervision_finished_at': 100,
                                  'stage_seconds_remaining': 10}}

    @staticmethod
    def write(path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    @staticmethod
    def hash(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def validate(self, **kwargs):
        return validate_result(self.context, clock=lambda: 101, resource_callback=lambda: None, **kwargs)

    def test_positive_evidence(self):
        result = self.validate()
        self.assertEqual((len(result['rows']), result['models_verified'], result['unique_run_ids']), (22, 110, 132))
        self.assertFalse(result['bart_sample_coverage']['convergence_verified'])

    def test_finalizer_publishes_validated_evidence(self):
        import csv
        import io
        import os
        from project_tools.all_stages.publish import finalize_run

        replacements = []
        replace = os.replace
        def track(source, destination):
            replacements.append(destination.name)
            replace(source, destination)
        with patch('project_tools.all_stages.publish.validate_result', side_effect=lambda context: self.validate()), \
             patch('project_tools.all_stages.publish.os.replace', side_effect=track):
            output = io.StringIO()
            self.assertEqual(finalize_run(self.context, stream=output), 0)
        self.assertEqual(replacements, ['results.csv', 'guard.json', 'complete.json'])
        with (self.paths.root / 'results.csv').open(newline='', encoding='utf-8') as file:
            self.assertEqual(len(list(csv.DictReader(file))), 22)
        marker = json.loads((self.paths.root / 'complete.json').read_text(encoding='utf-8'))
        self.assertEqual(marker['models_verified'], 110)
        self.assertIn('config_003_6', output.getvalue())

    def test_partial_excludes_forged_proofs(self):
        import io
        from project_tools.all_stages.publish import finalize_run
        self.context['guard']['reason'] = 'Resource breach'
        self.events[1]['proof_sha256'] = '0' * 64
        self.context['guard']['completed_events'] = self.events[:2]
        output = io.StringIO()
        self.assertEqual(finalize_run(self.context, stream=output), 1)
        self.assertIn('config_001_0', output.getvalue())
        self.assertNotIn('config_002_0', output.getvalue())
        self.assertFalse((self.paths.root / 'complete.json').exists())

    def test_interrupt_validation_never_commits(self):
        import io
        from project_tools.all_stages.publish import finalize_run
        with patch('project_tools.all_stages.publish.validate_result', side_effect=KeyboardInterrupt):
            self.assertEqual(finalize_run(self.context, stream=io.StringIO()), 130)
        self.assertFalse((self.paths.root / 'complete.json').exists())

    def test_display_failure_after_commit_is_not_training_failure(self):
        import io
        from project_tools.all_stages.publish import finalize_run
        class BrokenStream(io.StringIO):
            def write(self, value):
                raise BrokenPipeError('closed')
        with patch('project_tools.all_stages.publish.validate_result', side_effect=lambda context: self.validate()), \
             patch('project_tools.all_stages.publish.sys.stderr', new_callable=io.StringIO):
            self.assertEqual(finalize_run(self.context, stream=BrokenStream()), 0)
        self.assertTrue((self.paths.root / 'complete.json').exists())

    def test_resource_breach_is_not_ignored(self):
        calls = []

        def resources():
            calls.append(1)
            if len(calls) == 50:
                raise ValueError('resource breach')

        with self.assertRaisesRegex(ValueError, 'resource breach'):
            validate_result(self.context, clock=lambda: 101, resource_callback=resources)

    def test_deadline_can_expire_during_hashing(self):
        calls = []

        def clock():
            calls.append(1)
            return 110 if len(calls) > 50 else 101

        with self.assertRaisesRegex(ValueError, 'deadline'):
            validate_result(self.context, clock=clock, resource_callback=lambda: None)

    def test_invalid_marker_or_guard_rejected(self):
        for key, value in [('reason', 'stopped'), ('exit_code', 1), ('cleanup_errors', ['error'])]:
            with self.subTest(key=key):
                old = self.context['guard'][key]
                self.context['guard'][key] = value
                with self.assertRaises(ValueError):
                    self.validate()
                self.context['guard'][key] = old
        self.context['nonce'] = 'wrong'
        with self.assertRaises(ValueError):
            self.validate()

    def test_stale_proof_source_model_rows_database_and_deadline(self):
        tests = ('stale', 'proof', 'source', 'model', 'rows', 'database', 'deadline')
        for kind in tests:
            with self.subTest(kind=kind):
                self.setUp()
                if kind == 'stale':
                    self.events[0]['batch_id'] = 'f' * 32
                elif kind == 'proof':
                    Path(self.bindings[0]['proof_path']).write_text('{}', encoding='utf-8')
                elif kind == 'source':
                    self.source.write_text('changed', encoding='utf-8')
                elif kind == 'model':
                    next(self.paths.root.rglob('pipeline.pkl')).unlink()
                elif kind == 'rows':
                    self.marker['rows'][0]['F1'] = .7
                    self.write(self.marker_path, self.marker)
                elif kind == 'database':
                    self.connection.execute("UPDATE runs SET status='FAILED' WHERE rowid=1")
                    self.connection.commit()
                else:
                    self.context['guard']['stage_seconds_remaining'] = 1
                with self.assertRaises((ValueError, OSError)):
                    self.validate()
