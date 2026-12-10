import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from project_tools.all_stages.contracts import InvocationPaths


class WorkerTests(unittest.TestCase):
    def test_sequential_audited_worker_and_failure(self):
        worker = importlib.import_module('project_tools.all_stages.worker')
        from project_tools.all_stages import stages, fingerprints, audit_records
        for failing in (False, True, 'foreign', 'serialization', 'source'):
            with self.subTest(failing=failing), tempfile.TemporaryDirectory(prefix='worker space ') as temp:
                root = Path(temp)
                paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
                tracker = SimpleNamespace(uri='sqlite:///' + (paths.stage_root('001') / 'mlflow/mlflow.db').as_posix(),
                                          artifact_root=paths.stage_root('001') / 'mlflow/artifacts',
                                          client=SimpleNamespace(set_tag=lambda *args: tags.append(args)))
                tags, calls, events = [], [], []
                context = {'root': root}
                def capture(_):
                    calls.append('capture')
                    return {'source': 'hash'}
                def load(_):
                    calls.append('load')
                    return context
                def stage(number):
                    def run(*args):
                        calls.append(number)
                        if failing is True and number == '002':
                            raise RuntimeError('sensitive detail')
                        batch_id = number[-1] * 32
                        batch = paths.stage_root(number) / 'batches' / batch_id
                        batch.mkdir(parents=True)
                        manifest = batch / 'manifest.json'
                        manifest.write_text('{}', encoding='utf-8')
                        count = {'001': 9, '002': 6, '003': 7}[number]
                        runs = {f'cfg{i}_001': {'parent': f'{int(number)*100+i*6:032x}', 'children': [f'{int(number)*100+i*6+j+1:032x}' for j in range(5)]} for i in range(count)}
                        manifest.write_text(json.dumps({'run_ids': runs}), encoding='utf-8')
                        result = {'stage': number, 'invocation_id': paths.invocation_id, 'batch_id': batch_id, 'batch_dir': batch,
                                  'manifest_path': manifest, 'manifest': {'run_ids': runs}, 'run_ids': runs, 'tracking': tracker, 'tracking_uri': tracker.uri, 'context': context}
                        if failing == 'foreign' and number == '001':
                            result['invocation_id'] = 'f' * 32
                        if number == '002':
                            result['display_config_ids'] = {k: k.removesuffix('_001') + '_002' for k in runs}
                        return result
                    return run
                def audit(_, __, result, previous_snapshot=None):
                    calls.append(('audit', result['stage'], previous_snapshot))
                    old = [] if previous_snapshot is None else previous_snapshot['run_ids']
                    ids = [x for run in result['run_ids'].values() for x in [run['parent'], *run['children']]]
                    return {'stage': result['stage'], 'invocation_id': paths.invocation_id, 'batch_id': result['batch_id'],
                            'manifest_sha256': 'b' * 64, 'rows': [{'config_id': n} for n in result['run_ids']],
                            'run_ids': ids, 'run_count': len(ids), 'run_snapshot': {'run_ids': old + ids},
                            'models_verified': len(ids) // 6 * 5, 'bart_sampled_predictions': float('nan') if failing == 'serialization' else 100}
                def verify(_):
                    if failing == 'source' and '001' in calls:
                        raise ValueError('Source snapshot changed')
                with patch.object(fingerprints, 'capture_sources', capture), patch.object(fingerprints, 'verify_sources', verify), \
                     patch.object(stages, 'load_current_inputs', load), patch.object(stages, 'run_stage001', stage('001')), \
                     patch.object(stages, 'run_stage002', stage('002')), patch.object(stages, 'run_stage003', stage('003')), \
                     patch.object(audit_records, 'audit_stage_records', audit):
                    if failing:
                        with self.assertRaises((RuntimeError, ValueError)):
                            worker.run_worker(root, paths, events.append)
                        self.assertNotIn('003', calls)
                        self.assertEqual(events[-1]['event'], 'stage_failed')
                        self.assertNotIn('sensitive', json.dumps(events))
                    else:
                        result = worker.run_worker(root, paths, events.append)
                        self.assertEqual(result['status'], 'audited')
                        self.assertEqual(len(result['rows']), 22)
                        self.assertEqual(result['unique_run_ids'], 132)
                        self.assertEqual(result['models_verified'], 110)
                        self.assertEqual(calls[:2], ['capture', 'load'])
                        self.assertEqual(len(calls[5][2]['run_ids']), 54)
                        self.assertEqual([e['event'] for e in events], ['stage_started', 'stage_completed'] * 3)
                        self.assertEqual(len(tags), 132 * 2 + 36)
                        self.assertTrue(all(Path(p['proof_path']).is_file() for p in result['stages']))
                        json.dumps(result, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
