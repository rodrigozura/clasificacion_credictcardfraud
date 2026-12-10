"""The development adapter must reject unordered or unbound requests."""
import tempfile
import unittest
import json
import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from project_tools.reproduction import development, state


class DevelopmentTests(unittest.TestCase):
    def test_stage_05_requires_a_completed_04(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            record = state.complete_run(root, 'profesor', {'input': 'b' * 64})
            with self.assertRaises(ValueError):
                development.run_development(root, record, '05', lambda event: None)

    def test_unknown_stage_is_rejected(self):
        with self.assertRaises(ValueError):
            development.run_development(Path('.'), {}, '06', lambda event: None)

    def test_duplicate_run_ids_are_rejected(self):
        run = {'parent': 'a' * 32, 'children': ['a' * 32] * 5}
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            development._ids({'run_ids': {'x': run}})

    def test_execution_resume_and_foreign_run_rejection(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory).resolve()
            state.create_run(root, 'profesor', {'source': 'a' * 64})
            state.complete_run(root, 'profesor', {'input': 'b' * 64})
            sources = stack.enter_context(patch.object(development, 'source_snapshot', return_value={'source': 'a' * 64}))
            original_hash = development.sha256
            stack.enter_context(patch.object(development, 'sha256', side_effect=
                lambda path: 'b' * 64 if Path(path) == root / 'input' else original_hash(path)))
            snapshot = {'fixture': 'snapshot'}
            stack.enter_context(patch.object(development, 'capture_sources', return_value=snapshot))
            stack.enter_context(patch.object(development, 'verify_sources'))
            stack.enter_context(patch.object(development.stages, 'load_current_inputs', side_effect=lambda root: {'root': root}))
            stack.enter_context(patch('stage3_comparison.production.verify_run_snapshot'))
            events, calls = [], []
            tracker = None

            def engine(which, paths, context, callback):
                nonlocal tracker
                calls.append(which)
                callback({'event': 'configuration_started', 'algorithm': 'fixture'})
                batch_id = {'001': '1', '002': '2', '003': '3'}[which] * 32
                batch = paths.stage_root(which) / 'batches' / batch_id
                batch.mkdir(parents=True)
                if tracker is None:
                    tracking_root = paths.stage_root('001') / 'mlflow'
                    tracking_root.mkdir(parents=True)
                    tracker = SimpleNamespace(uri='sqlite:///' + (tracking_root / 'mlflow.db').as_posix(),
                                              artifact_root=tracking_root / 'artifacts', experiment_id='1',
                                              client=SimpleNamespace(set_tag=lambda *args: None))
                    with closing(sqlite3.connect(tracking_root / 'mlflow.db')) as db:
                        db.execute('CREATE TABLE runs (run_uuid TEXT)')
                count = {'001': 9, '002': 6, '003': 7}[which]
                offset = {'001': 0, '002': 100, '003': 200}[which]
                runs = {f'config{i}_001': {'parent': f'{offset+i*6:032x}',
                                           'children': [f'{offset+i*6+j:032x}' for j in range(1, 6)]}
                        for i in range(count)}
                with closing(sqlite3.connect(paths.stage_root('001') / 'mlflow' / 'mlflow.db')) as db:
                    db.executemany('INSERT INTO runs VALUES (?)', [(i,) for run in runs.values()
                                   for i in [run['parent'], *run['children']]])
                    db.commit()
                manifest = {'batch_id': batch_id, 'batch_dir': str(batch), 'run_ids': runs,
                            'tracking_uri': tracker.uri, 'experiment_id': '1'}
                for name in runs:
                    for fold in range(5):
                        model = batch / name / f'fold_{fold}' / 'pipeline.pkl'
                        model.parent.mkdir(parents=True)
                        model.write_bytes(b'synthetic model')
                (batch / 'manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                (batch / 'comparison.csv').write_text('fixture', encoding='utf-8')
                result = {'stage': which, 'invocation_id': paths.invocation_id, 'batch_id': batch_id,
                          'batch_dir': batch, 'manifest_path': batch / 'manifest.json', 'manifest': manifest,
                          'run_ids': runs, 'tracking_uri': tracker.uri, 'tracking': tracker, 'context': context}
                if which == '002':
                    result['display_config_ids'] = {name: name.removesuffix('_001') + '_002' for name in runs}
                return result

            def audit(root, paths, result, previous_snapshot=None):
                ids = sorted(development._ids(result))
                return {'stage': result['stage'], 'invocation_id': paths.invocation_id,
                        'batch_id': result['batch_id'], 'manifest_sha256': original_hash(result['manifest_path']),
                        'run_ids': ids, 'rows': [{'config_id': name} for name in result['run_ids']],
                        'models_verified': len(result['run_ids']) * 5,
                        'model_sha256': {name: [original_hash(result['batch_dir'] / name / f'fold_{fold}' / 'pipeline.pkl')
                                                for fold in range(5)] for name in result['run_ids']},
                        'run_snapshot': {'run_ids': sorted(ids + (previous_snapshot['run_ids'] if previous_snapshot else []))}}

            stack.enter_context(patch.object(development, '_tracker', side_effect=lambda paths, manifest: tracker))
            stack.enter_context(patch.object(development, 'audit_stage_records', side_effect=audit))
            stack.enter_context(patch.object(development.stages, 'run_stage001', side_effect=
                lambda root, paths, context, progress_callback: engine('001', paths, context, progress_callback)))
            stack.enter_context(patch.object(development.stages, 'run_stage002', side_effect=
                lambda root, paths, first, progress_callback: engine('002', paths, first['context'], progress_callback)))
            stack.enter_context(patch.object(development.stages, 'run_stage003', side_effect=
                lambda root, paths, first, second, progress_callback: engine('003', paths, first['context'], progress_callback)))
            run = lambda stage: development.run_development(root, state.load_run(root, 'profesor'), stage, events.append)
            self.assertEqual(len(run('04')['rows']), 9)
            result = run('05')
            self.assertEqual((len(result['rows']), len(result['cumulative_rows'])), (13, 22))
            self.assertEqual(len(run('04')['rows']), 9)
            self.assertEqual(run('05')['status'], 'reused')
            self.assertEqual(calls, ['001', '002', '003'])
            self.assertTrue(any(event['event'] == 'configuration_started' for event in events))
            sources.return_value = {'source': 'c' * 64}
            with self.assertRaisesRegex(ValueError, 'sources'):
                run('05')
            sources.return_value = {'source': 'a' * 64}
            first = result['stages'][0]
            proof = (root / 'artifacts/full_pipeline' / state.load_run(root, 'profesor')['invocation_id'] /
                     'stage001/batches' / first['batch_id'] / 'proof.json')
            saved = proof.read_bytes()
            proof.write_bytes(saved + b' ')
            with self.assertRaisesRegex(ValueError, 'evidence changed'):
                run('04')
            proof.write_bytes(saved)
            database = Path(tracker.uri.removeprefix('sqlite:///'))
            with closing(sqlite3.connect(database)) as db:
                db.execute('INSERT INTO runs VALUES (?)', ('f' * 32,))
                db.commit()
            with self.assertRaisesRegex(ValueError, 'Unexpected database run IDs'):
                run('04')
