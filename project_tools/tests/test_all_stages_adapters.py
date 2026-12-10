"""Isolation contract tests; no model fitting or tracking clients are used."""
import tempfile
import unittest
import json
import hashlib
import sys
import types
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from project_tools.all_stages.contracts import InvocationPaths


class InvocationPathsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='pipeline fixture ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'artifacts' / 'full_pipeline'
        self.invocation_id = 'a' * 32
        self.paths = InvocationPaths(self.root, self.invocation_id)

    def test_paths_and_tracker_are_bound_to_one_invocation(self):
        owned = self.root / self.invocation_id
        self.assertEqual(self.paths.stage_root('001'), owned / 'stage001')
        tracker = SimpleNamespace(uri='sqlite:///' + (owned / 'stage001/mlflow/mlflow.db').as_posix(),
                                  artifact_root=owned / 'stage001/mlflow/artifacts')
        self.paths.validate_tracker(tracker)
        batch_id = 'b' * 32
        batch = owned / 'stage002/batches' / batch_id
        self.assertEqual(self.paths.validate_batch('002', batch_id, batch), batch)

    def test_rejects_invalid_invocation_batch_and_store(self):
        with self.assertRaises(ValueError):
            InvocationPaths(self.root, '../outside')
        with self.assertRaises(ValueError):
            self.paths.validate_batch('001', 'b' * 32, self.root / ('b' * 32))
        with self.assertRaises(ValueError):
            self.paths.validate_batch('004', 'b' * 32, self.root / ('b' * 32))
        tracker = SimpleNamespace(uri='sqlite:///' + (self.root / 'old/mlflow.db').as_posix(),
                                  artifact_root=self.root / 'old/artifacts')
        with self.assertRaises(ValueError):
            self.paths.validate_tracker(tracker)


class Stage001Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='stage fixture ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'project'
        self.paths = InvocationPaths(self.root / 'artifacts/full_pipeline', uuid.uuid4().hex)
        self.data, self.indices = object(), object()
        self.configurations = {f'config_{i}_001': {'params': {'n': i}} for i in range(8)}
        self.configurations['bart_001'] = {'params': {'sampling': 'unchanged'}}
        self.provenance = {'source': 'current'}
        self.batch_id = uuid.uuid4().hex
        self.batch = self.paths.stage_root('001') / 'batches' / self.batch_id
        self.batch.mkdir(parents=True)
        self.runs = {name: {'parent': uuid.uuid4().hex,
                            'children': [uuid.uuid4().hex for _ in range(5)]}
                     for name in self.configurations}
        tracker_root = self.paths.stage_root('001') / 'mlflow'
        self.tracker = SimpleNamespace(uri='sqlite:///' + (tracker_root / 'mlflow.db').as_posix(),
                                       artifact_root=tracker_root / 'artifacts')
        self.manifest = {'batch_id': self.batch_id, 'batch_dir': str(self.batch),
                         'configurations': self.configurations, 'provenance': self.provenance,
                         'run_ids': self.runs, 'tracking_uri': self.tracker.uri,
                         'artifact_root': self.tracker.artifact_root.as_uri()}
        (self.batch / 'manifest.json').write_text(json.dumps(self.manifest), encoding='utf-8')
        (self.batch / 'comparison.csv').write_text('config_id\nexample\n', encoding='utf-8')
        self.result = {'batch_dir': self.batch, 'run_ids': self.runs, 'tracking': self.tracker,
                       'tracking_uri': self.tracker.uri, 'manifest': self.manifest}
        self.engine = types.ModuleType('scripts.train_comparison')
        self.engine.load_inputs = Mock(return_value=(self.data, self.indices, self.configurations, self.provenance))
        self.engine.run_comparison = Mock(return_value=self.result)
        self.modules = patch.dict(sys.modules, {'scripts.train_comparison': self.engine})
        self.modules.start()
        self.addCleanup(self.modules.stop)

    def test_load_and_run_bind_native_objects_and_private_paths(self):
        from project_tools.all_stages.stages import load_current_inputs, run_stage001
        context = load_current_inputs(self.root)
        self.engine.load_inputs.assert_called_once_with(
            self.root.parent / 'creditcard.csv', self.root / 'artifacts/splits/academic_indices.csv',
            self.root / 'artifacts/splits/academic_manifest.json',
            self.root / 'artifacts/preparation/preparation_manifest.json',
            self.root / 'configs/training.json')
        result = run_stage001(self.root, self.paths, context=context)
        self.engine.run_comparison.assert_called_once_with(
            self.data, self.indices, training_root=self.paths.stage_root('001'),
            configurations=self.configurations, provenance=self.provenance, publish_latest=False)
        self.assertIs(result['tracking'], self.tracker)
        self.assertIs(result['context'], context)
        self.assertIs(result['native_result'], self.result)
        self.assertIs(self.engine.run_comparison.call_args.kwargs['configurations'], self.configurations)
        self.assertEqual(result['batch_id'], self.batch_id)
        self.assertEqual(result['comparison_path'], self.batch / 'comparison.csv')
        self.assertEqual(result['audit_status'], 'saved_pending_audit')

    def test_rejects_foreign_tracker_and_stale_batch(self):
        from project_tools.all_stages.stages import load_current_inputs, run_stage001
        context = load_current_inputs(self.root)
        self.tracker.uri = 'sqlite:///foreign/mlflow.db'
        with self.assertRaises(ValueError):
            run_stage001(self.root, self.paths, context)
        self.tracker.uri = self.result['tracking_uri']
        self.manifest['batch_id'] = uuid.uuid4().hex
        with self.assertRaises(ValueError):
            run_stage001(self.root, self.paths, context)
        self.manifest['batch_id'] = self.batch_id
        self.result['batch_dir'] = self.root / 'old' / self.batch_id
        with self.assertRaises(ValueError):
            run_stage001(self.root, self.paths, context)

    def test_rejects_duplicate_run_ids(self):
        from project_tools.all_stages.stages import load_current_inputs, run_stage001
        context = load_current_inputs(self.root)
        first = next(iter(self.runs.values()))
        first['children'][0] = first['parent']
        with self.assertRaises(ValueError):
            run_stage001(self.root, self.paths, context)


class DownstreamAdapterTests(unittest.TestCase):
    def setUp(self):
        import pandas as pd
        from rf_xgb_adjustments import production
        from stage3_comparison import tracking
        self.pd, self.production, self.tracking = pd, production, tracking
        self.tmp = tempfile.TemporaryDirectory(prefix='downstream fixture ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'project'
        self.paths = InvocationPaths(self.root / 'artifacts/full_pipeline', uuid.uuid4().hex)
        project = Path(__file__).resolve().parents[2]
        self.files = {'source': self.root.parent / 'creditcard.csv',
                      'index': self.root / 'artifacts/splits/academic_indices.csv',
                      'split_manifest': self.root / 'artifacts/splits/academic_manifest.json',
                      'preparation_manifest': self.root / 'artifacts/preparation/preparation_manifest.json',
                      'config': self.root / 'configs/training.json'}
        for path in [*self.files.values(), self.root / 'rf_xgb_adjustments/configurations.json',
                     self.root / '04_entrenamiento_comparacion.ipynb', self.root / 'requirements.txt']:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('fixture', encoding='utf-8')
        for relative in ('configs/training.json', 'rf_xgb_adjustments/configurations.json'):
            (self.root / relative).write_bytes((project / relative).read_bytes())
        self.configs = json.loads(self.files['config'].read_text(encoding='utf-8'))
        self.provenance = {key: hashlib.sha256(path.read_bytes()).hexdigest()
                           for key, path in self.files.items()}
        self.data = pd.DataFrame({'Class': [0, 1, 0, 1, 0]})
        self.indices = pd.DataFrame({'row_index': range(5), 'partition': ['development'] * 5,
                                     'validation_fold': range(5)})
        self.context = {'root': self.root, 'data': self.data, 'indices': self.indices,
                        'configurations': self.configs, 'provenance': self.provenance}
        tracker_root = self.paths.stage_root('001') / 'mlflow'
        self.tracker = SimpleNamespace(uri='sqlite:///' + (tracker_root / 'mlflow.db').as_posix(),
                                       artifact_root=tracker_root / 'artifacts', experiment_id='1')
        batch_id = uuid.uuid4().hex
        batch = self.paths.stage_root('001') / 'batches' / batch_id
        batch.mkdir(parents=True)
        runs = self.make_runs(self.configs)
        manifest = {'batch_id': batch_id, 'batch_dir': str(batch), 'configurations': self.configs,
                    'provenance': self.provenance, 'versions': {'fixture': '1'},
                    'tracking_uri': self.tracker.uri, 'run_ids': runs}
        (batch / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        for name in ('random_forest_001', 'xgboost_001', 'knn_001', 'logistic_001', 'tree_001'):
            self.write_oof(batch / f'{name}_oof.csv')
        self.first = {'stage': '001', 'invocation_id': self.paths.invocation_id, 'batch_id': batch_id,
                      'batch_dir': batch, 'tracking': self.tracker, 'tracking_uri': self.tracker.uri,
                      'context': self.context, 'manifest': manifest, 'run_ids': runs}

    @staticmethod
    def make_runs(configs):
        return {name: {'parent': uuid.uuid4().hex, 'children': [uuid.uuid4().hex for _ in range(5)]}
                for name in configs}

    def write_oof(self, path):
        self.pd.DataFrame({'row_index': range(5), 'fold': range(5),
                           'y_true': [0, 1, 0, 1, 0], 'y_pred': [0, 1, 0, 1, 0]}).to_csv(path, index=False)

    def fake_adjustments(self, bundle, output_root, tracker, publish_latest):
        self.assertIs(tracker, self.tracker)
        self.assertFalse(publish_latest)
        self.assertIs(bundle['data'], self.data)
        self.assertEqual(bundle['source_batch_id'], self.first['batch_id'])
        self.assertEqual(len(bundle['configurations']), 6)
        self.assertEqual(bundle['reference_runs']['xgboost_001'], self.first['run_ids']['xgboost_001'])
        self.assertIn(str((self.first['batch_dir'] / 'manifest.json').resolve()), bundle['source_snapshot'])
        batch_id = uuid.uuid4().hex
        batch = output_root / 'batches' / batch_id
        batch.mkdir(parents=True)
        self.write_oof(batch / 'xgb_300_lr005_001_oof.csv')
        (batch / 'comparison.csv').write_text('config_id\nfixture\n', encoding='utf-8')
        manifest = {'batch_id': batch_id, 'batch_dir': str(batch), 'run_ids': self.make_runs(bundle['configurations']),
                    'configurations': bundle['configurations'], 'source_batch_id': bundle['source_batch_id'],
                    'reference_runs': bundle['reference_runs'], 'source_snapshot': bundle['source_snapshot'],
                    'provenance': bundle['provenance'], 'tracking_uri': tracker.uri,
                    'artifact_sha256': {'xgb_300_lr005_001_oof.csv': hashlib.sha256(
                        (batch / 'xgb_300_lr005_001_oof.csv').read_bytes()).hexdigest()}}
        (batch / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
        return manifest

    def fake_record(self, data, indices, name, config, batch, tracker, metadata):
        self.assertIs(data, self.data)
        self.assertIs(indices, self.indices)
        self.assertIs(tracker, self.tracker)
        self.assertEqual(metadata['source_batch_id'], self.first['batch_id'])
        self.write_oof(batch / f'{name}_oof.csv')
        (batch / f'{name}_folds.csv').write_text('fold\n0\n', encoding='utf-8')
        (batch / f'{name}_oof_confusion.png').write_bytes(b'fixture image')
        for fold in range(5):
            directory = batch / name / f'fold_{fold}'
            directory.mkdir(parents=True)
            for filename in ('pipeline.pkl', 'fold_evidence.json', 'confusion_matrix.png'):
                (directory / filename).write_bytes(b'fixture evidence')
        summary = {f'cv_{metric}_{suffix}': 0.5 for metric in ('accuracy', 'precision', 'recall', 'f1')
                   for suffix in ('mean', 'std')}
        return {'summary': summary, 'runs': self.make_runs([name])[name]}

    def test_stage002_and_stage003_bind_fresh_inputs_and_evidence(self):
        from project_tools.all_stages.stages import run_stage002, run_stage003
        with patch.object(self.production, 'run_adjustments', side_effect=self.fake_adjustments) as adjustment:
            second = run_stage002(self.root, self.paths, self.first)
        self.assertEqual(adjustment.call_count, 1)
        self.assertEqual(second['audit_status'], 'saved_pending_audit')
        with patch.object(self.tracking, 'record_configuration', side_effect=self.fake_record) as record:
            third = run_stage003(self.root, self.paths, self.first, second)
        self.assertEqual(record.call_count, 7)
        self.assertEqual(len([key for key in third['manifest']['artifact_sha256'] if key.endswith('pipeline.pkl')]), 35)
        for name, binding in third['manifest']['reference_bindings'].items():
            expected = second if name.startswith('xgb_') else self.first
            self.assertEqual(binding['batch_id'], expected['batch_id'])
        self.assertEqual(third['audit_status'], 'saved_pending_audit')

    def test_rejects_stale_inputs_foreign_tracker_and_mutated_parameters(self):
        from project_tools.all_stages.stages import run_stage002, run_stage003
        with patch.object(self.production, 'run_adjustments', side_effect=self.fake_adjustments):
            second = run_stage002(self.root, self.paths, self.first)
        self.tracker.uri = 'sqlite:///foreign/mlflow.db'
        with self.assertRaises(ValueError):
            run_stage003(self.root, self.paths, self.first, second)
        self.tracker.uri = self.first['tracking_uri']
        second['manifest']['configurations']['xgb_300_lr005_001']['params']['max_depth'] = 99
        with self.assertRaises(ValueError):
            run_stage003(self.root, self.paths, self.first, second)
        self.first['batch_id'] = uuid.uuid4().hex
        with self.assertRaises(ValueError):
            run_stage002(self.root, self.paths, self.first)

    def test_rejects_mismatched_reference_rows_before_training(self):
        from project_tools.all_stages.stages import run_stage002
        path = self.first['batch_dir'] / 'random_forest_001_oof.csv'
        frame = self.pd.read_csv(path)
        frame.loc[0, 'y_true'] = 1
        frame.to_csv(path, index=False)
        with patch.object(self.production, 'run_adjustments') as run:
            with self.assertRaises(ValueError):
                run_stage002(self.root, self.paths, self.first)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
