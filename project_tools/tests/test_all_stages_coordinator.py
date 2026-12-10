import contextlib
import importlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock


class NoUnexpectedSpawn(unittest.TestCase):
    def setUp(self):
        blocker = patch('subprocess.Popen', side_effect=AssertionError('Unexpected real spawn'))
        blocker.start()
        self.addCleanup(blocker.stop)


class EntryTests(NoUnexpectedSpawn):
    def test_help_does_not_import_preflight_or_create_files(self):
        entry = importlib.import_module('project_tools.run_all_stages')
        with tempfile.TemporaryDirectory() as temp, patch.object(entry, 'ROOT', Path(temp)):
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as error:
                entry.main(['--help'])
            self.assertEqual(error.exception.code, 0)
            self.assertEqual(list(Path(temp).iterdir()), [])


class WiringTests(NoUnexpectedSpawn):
    def test_not_ready_has_no_side_effects(self):
        from project_tools.all_stages import coordinator
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(coordinator, 'collect_preflight', return_value={'ready': False}), \
             patch.object(coordinator, 'supervise') as supervise:
            with self.assertRaises(ValueError):
                coordinator.run_supervised(Path(temp), stream=io.StringIO())
            supervise.assert_not_called()
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_ready_passes_owned_command_through_supervisor_to_one_popen(self):
        from project_tools.all_stages import coordinator, supervisor
        with tempfile.TemporaryDirectory(prefix='project space ') as temp:
            root = Path(temp).resolve()
            child = Mock(pid=123, stdout=io.StringIO(''))
            child.poll.return_value = 0
            with patch.object(coordinator, 'collect_preflight', return_value={'ready': True}), \
                 patch.object(supervisor.subprocess, 'Popen', return_value=child) as popen, \
                 patch.object(supervisor.psutil, 'virtual_memory') as memory, \
                 patch.object(supervisor.shutil, 'disk_usage') as disk:
                memory.return_value.available = 4 * supervisor.GIB
                disk.return_value.free = 25 * supervisor.GIB
                context = coordinator.run_supervised(root, stream=io.StringIO())
            self.assertEqual(popen.call_count, 1)
            command = popen.call_args.args[0]
            paths = context['paths']
            self.assertEqual(command, [sys.executable, '-m', 'project_tools.run_all_stages',
                                       '--internal-worker', paths.invocation_id,
                                       '--internal-nonce', context['nonce']])
            self.assertEqual(popen.call_args.kwargs['cwd'], root)
            self.assertEqual(context['result_path'], paths.root / 'worker_result.json')
            owner = json.loads((paths.root / 'owner.json').read_text())
            self.assertEqual(owner, {'root': str(root), 'invocation_id': paths.invocation_id,
                                     'parent_pid': os.getpid(), 'nonce': context['nonce']})
            self.assertIsNotNone(context['guard']['reason'])
            self.assertFalse(context['progress'].finished)

    def test_hidden_worker_authentication_and_event_marker(self):
        from project_tools import run_all_stages as entry
        from project_tools.all_stages import worker
        from project_tools.all_stages.contracts import InvocationPaths
        from project_tools.all_stages.supervisor import EVENT_PREFIX
        with tempfile.TemporaryDirectory(prefix='worker space ') as temp:
            root = Path(temp).resolve()
            paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
            paths.root.mkdir(parents=True)
            owner = {'root': str(root), 'invocation_id': paths.invocation_id,
                     'parent_pid': os.getppid(), 'nonce': 'b' * 64}
            owner_path = paths.root / 'owner.json'
            owner_path.write_text(json.dumps(owner), encoding='utf-8')
            result_path = paths.root / 'worker_result.json'
            output = io.StringIO()
            def work(actual_root, actual_paths, emit):
                self.assertEqual(actual_root, root)
                emit({'event': 'stage_started', 'stage': '001', 'invocation_id': actual_paths.invocation_id})
                emit({'event': 'stage_completed', 'stage': '001', 'invocation_id': actual_paths.invocation_id,
                      'batch_id': '1' * 32, 'proof_path': str(actual_paths.stage_root('001') / 'batches' / ('1' * 32) / 'proof.json'),
                      'proof_sha256': 'f' * 64})
                return {'status': 'audited', 'invocation_id': actual_paths.invocation_id, 'rows': []}
            with patch.object(entry, 'ROOT', root), patch.object(worker, 'run_worker', side_effect=work) as run, \
                 contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(entry.main(['--internal-worker', paths.invocation_id, '--internal-nonce', 'c' * 64]), 1)
                owner_path.write_text(json.dumps(dict(owner, parent_pid=-1)), encoding='utf-8')
                self.assertEqual(entry.main(['--internal-worker', paths.invocation_id, '--internal-nonce', owner['nonce']]), 1)
                run.assert_not_called()
                self.assertFalse(result_path.exists())
                owner_path.write_text(json.dumps(owner), encoding='utf-8')
                self.assertEqual(entry.main(['--internal-worker', paths.invocation_id, '--internal-nonce', owner['nonce']]), 0)
            run.assert_called_once()
            lines = output.getvalue().splitlines()
            self.assertTrue(all(line.startswith(EVENT_PREFIX) for line in lines))
            events = [json.loads(line[len(EVENT_PREFIX):]) for line in lines]
            self.assertEqual(events[0], {'event': 'stage_started', 'stage': '001', 'invocation_id': paths.invocation_id})
            self.assertEqual(events[1]['proof_sha256'], 'f' * 64)
            self.assertEqual(Path(events[1]['proof_path']), paths.stage_root('001') / 'batches' / ('1' * 32) / 'proof.json')
            result = json.loads(result_path.read_text(encoding='utf-8'))
            self.assertEqual((result['status'], result['nonce'], result['invocation_id']), ('audited', owner['nonce'], paths.invocation_id))

    def test_preflight_and_default_refuse_without_writing_when_not_ready(self):
        entry = importlib.import_module('project_tools.run_all_stages')
        from project_tools.all_stages import preflight, coordinator, supervisor
        with tempfile.TemporaryDirectory() as temp, patch.object(entry, 'ROOT', Path(temp)), \
             patch.object(preflight, 'collect_preflight', return_value={'ready': False, 'errors': ['not ready']}), \
             patch.object(coordinator, 'run_supervised', side_effect=AssertionError('Unexpected supervisor dispatch')), \
             patch.object(supervisor.subprocess, 'Popen', side_effect=AssertionError('Unexpected real spawn')), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(entry.main(['--preflight']), 1)
            self.assertEqual(entry.main([]), 1)
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_default_dispatches_to_publisher_when_ready(self):
        entry = importlib.import_module('project_tools.run_all_stages')
        from project_tools.all_stages import preflight, coordinator, supervisor, publish
        with tempfile.TemporaryDirectory() as temp, patch.object(entry, 'ROOT', Path(temp)), \
             patch.object(preflight, 'collect_preflight', return_value={'ready': True, 'errors': []}), \
             patch.object(coordinator, 'run_supervised', return_value={'fixture': True}) as run, \
             patch.object(publish, 'finalize_run', return_value=0) as finalize, \
             patch.object(supervisor.subprocess, 'Popen', side_effect=AssertionError('Unexpected real spawn')), \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(entry.main([]), 0)
            run.assert_called_once_with(Path(temp), 4)
            finalize.assert_called_once_with({'fixture': True})
            self.assertEqual(list(Path(temp).iterdir()), [])

    def test_default_propagates_publisher_failure(self):
        entry = importlib.import_module('project_tools.run_all_stages')
        from project_tools.all_stages import preflight, coordinator, publish
        with patch.object(preflight, 'collect_preflight', return_value={'ready': True}), \
             patch.object(coordinator, 'run_supervised', return_value={}), \
             patch.object(publish, 'finalize_run', return_value=1), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(entry.main([]), 1)


if __name__ == '__main__':
    unittest.main()
