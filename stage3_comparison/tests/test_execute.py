"""Safety checks for the Stage 3 command-line boundary."""
import unittest
import tempfile
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd

from stage3_comparison import execute


class ExecuteTests(unittest.TestCase):
    def test_observed_breach_remains_failure_after_clean_exit(self):
        healthy = {'available_memory_bytes': 4 * execute.GIB, 'free_disk_bytes': 21 * execute.GIB}
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            pointer = root / 'artifacts/stage3_comparison/latest_comparison.json'
            pointer.parent.mkdir(parents=True)
            pointer.write_text('previous audited pointer')
            stack.enter_context(patch.object(execute, 'ROOT', root))
            stack.enter_context(patch.object(execute, 'preflight', return_value={'resources_ok': True, 'resources': healthy}))
            stack.enter_context(patch.object(execute, 'resources', return_value=healthy))
            child = MagicMock(pid=123, returncode=0)
            child.poll.side_effect = [None, 0]
            owner = MagicMock(pid=123)
            owner.children.return_value = []
            owner.memory_info.return_value.rss = execute.MAX_RSS + 1
            stack.enter_context(patch.object(execute.psutil, 'Process', return_value=owner))
            stack.enter_context(patch.object(execute.subprocess, 'Popen', return_value=child))
            with self.assertRaises(SystemExit):
                execute.guarded()
            import json
            record = json.loads(next(root.glob('artifacts/stage3_comparison/guards/*/guard.json')).read_text())
            self.assertIsNotNone(record['reason'])
            self.assertEqual(pointer.read_text(), 'previous audited pointer')

    def test_low_resources_refuse_launch(self):
        with patch.object(execute, 'preflight', return_value={'resources_ok': False}), \
             patch.object(execute.subprocess, 'Popen') as launch:
            with self.assertRaises(ValueError):
                execute.guarded()
            launch.assert_not_called()

    def test_check_only_delegates_to_auditor(self):
        with patch('stage3_comparison.audit.audit_saved_results', return_value={'status': 'verified'}) as audit:
            self.assertEqual(execute.check_only('abc'), {'status': 'verified'})
            audit.assert_called_once_with(execute.ROOT, 'abc')

    def test_synthetic_preflight_is_read_only_and_accepts_empty_baseline(self):
        from stage3_comparison.registry import DECLARATIONS
        bundle = {'data': pd.DataFrame({'x': [1, 2]}),
                  'indices': pd.DataFrame({'partition': ['development', 'test'],
                                           'validation_fold': [0, None]}),
                  'source_batch_id': 'source', 'provenance': {}, 'source_snapshot': {}, 'versions': {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch('stage3_comparison.inputs.load_stage3_inputs', return_value=bundle) as loader, \
                 patch('stage3_comparison.production.capture_run_snapshot', return_value={'run_ids': []}), \
                 patch('stage3_comparison.registry.resolve_configurations', return_value=dict.fromkeys(DECLARATIONS, {})), \
                 patch.object(execute, 'resources', return_value={'available_memory_bytes': 4 * execute.GIB,
                                                                   'free_disk_bytes': 21 * execute.GIB}):
                result = execute.preflight(root, expected_baseline=0)
            loader.assert_called_once_with(root)
            self.assertEqual(result['baseline_runs'], 0)
            self.assertEqual(result['expected_new_runs'], 42)
            self.assertEqual(list(root.iterdir()), [])

    def test_terminate_only_provided_tree(self):
        parent, child, stranger = MagicMock(), MagicMock(), MagicMock()
        with patch.object(execute.psutil, 'wait_procs', return_value=([], [child])):
            execute.stop_owned([parent, child])
        parent.terminate.assert_called_once()
        child.terminate.assert_called_once()
        child.kill.assert_called_once()
        stranger.terminate.assert_not_called()
        stranger.kill.assert_not_called()

    def test_batch_id_requires_audit_mode(self):
        with self.assertRaises(SystemExit):
            execute.main(['--batch-id', 'abc'])

    def test_guard_lifecycle_never_retries(self):
        healthy = {'available_memory_bytes': 4 * execute.GIB, 'free_disk_bytes': 21 * execute.GIB}
        for scenario in ('success', 'nonzero', 'threshold', 'missing', 'race', 'monitor_error', 'launch_error'):
            with self.subTest(scenario=scenario), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                stack.enter_context(patch.object(execute, 'ROOT', Path(directory)))
                stack.enter_context(patch.object(execute, 'preflight', return_value={'resources_ok': True, 'resources': healthy}))
                stack.enter_context(patch.object(execute, 'resources', return_value=healthy))
                stack.enter_context(patch.object(execute.time, 'sleep'))
                child = MagicMock(pid=123, returncode=0)
                child.poll.return_value = 0
                owner = MagicMock(pid=123)
                owner.children.return_value = []
                owner.memory_info.return_value.rss = execute.MAX_RSS + 1 if scenario in ('threshold', 'race') else 1
                if scenario == 'nonzero':
                    child.returncode = 7
                    child.poll.return_value = 7
                if scenario in ('threshold', 'race', 'monitor_error'):
                    child.poll.side_effect = [None, 0 if scenario == 'race' else None]
                if scenario == 'missing':
                    child.poll.return_value = None
                monitor = stack.enter_context(patch.object(execute.psutil, 'Process', return_value=owner))
                if scenario == 'missing':
                    monitor.side_effect = execute.psutil.NoSuchProcess(123)
                if scenario == 'monitor_error':
                    owner.children.side_effect = RuntimeError('monitor failed')
                launch = stack.enter_context(patch.object(execute.subprocess, 'Popen', return_value=child))
                if scenario == 'launch_error':
                    launch.side_effect = OSError('launch failed')
                stop = stack.enter_context(patch.object(execute, 'stop_owned'))
                publish = stack.enter_context(patch('stage3_comparison.production.publish_validated_batch'))
                if scenario in ('nonzero', 'threshold', 'missing', 'race'):
                    with self.assertRaises(SystemExit):
                        execute.guarded()
                elif scenario in ('monitor_error', 'launch_error'):
                    with self.assertRaises((RuntimeError, OSError)):
                        execute.guarded()
                else:
                    execute.guarded()
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[0][-1], '--worker')
                self.assertEqual(stop.call_count, int(scenario == 'threshold'))
                self.assertEqual(child.terminate.call_count, int(scenario in ('missing', 'monitor_error')))
                self.assertEqual(publish.call_count, int(scenario == 'success'))
