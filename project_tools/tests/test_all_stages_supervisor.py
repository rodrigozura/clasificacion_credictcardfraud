import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from project_tools.all_stages import supervisor
from project_tools.all_stages.contracts import InvocationPaths


class SupervisorTests(unittest.TestCase):
    def test_invalid_timeout_does_not_spawn(self):
        with patch.object(supervisor.subprocess, 'Popen') as popen:
            result = supervisor.supervise(['worker'], root='.', paths=None,
                                          timeout_hours=0, stream=io.StringIO())
        self.assertIsNotNone(result['reason'])
        popen.assert_not_called()

    def run_events(self, factory, *, rss=None):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
            (paths.root / 'logs').mkdir(parents=True)
            lines = factory(paths)
            child = Mock(pid=123, stdout=io.StringIO(''.join(
                supervisor.EVENT_PREFIX + json.dumps(event) + '\n' for event in lines)))
            child.poll.return_value = 0 if rss is None else None
            process = Mock(pid=123)
            process.children.return_value = []
            process.create_time.return_value = 12
            process.memory_info.return_value.rss = rss or 0
            stream = io.StringIO()
            with patch.object(supervisor.subprocess, 'Popen', return_value=child) as popen, \
                 patch.object(supervisor.psutil, 'virtual_memory') as memory, \
                 patch.object(supervisor.shutil, 'disk_usage') as disk, \
                 patch.object(supervisor.psutil, 'Process', return_value=process), \
                 patch.object(supervisor.psutil, 'wait_procs', return_value=([], [])):
                memory.return_value.available = 4 * supervisor.GIB
                disk.return_value.free = 25 * supervisor.GIB
                result = supervisor.supervise(['worker'], root=root, paths=paths, stream=stream, interval=.2)
            self.assertEqual(popen.call_count, 1)
            return result, stream.getvalue(), child

    @staticmethod
    def ordered(paths):
        events = []
        for stage in ('001', '002', '003'):
            batch = stage[2] * 32
            common = {'stage': stage, 'invocation_id': paths.invocation_id}
            events.append(dict(common, event='stage_started'))
            events.append(dict(common, event='stage_completed', batch_id=batch,
                               proof_path=str(paths.stage_root(stage) / 'batches' / batch / 'proof.json'),
                               proof_sha256='f' * 64))
        return events

    def test_ordered_events_are_only_closing(self):
        result, output, _ = self.run_events(self.ordered)
        self.assertIsNone(result['reason'])
        self.assertEqual(len(result['completed_events']), 3)
        self.assertGreater(result['stage_seconds_remaining'], 0)
        self.assertGreater(result['supervision_finished_at'], 0)
        self.assertIn('closing', output)
        self.assertNotIn('3/3 Completed', output)
        self.assertNotIn('\r', output)
        self.assertNotIn('\x1b', output)

    def test_stale_and_repeated_events_fail(self):
        for events in (lambda p: [dict(self.ordered(p)[0], invocation_id='b' * 32)],
                       lambda p: [self.ordered(p)[0], self.ordered(p)[0]]):
            with self.subTest(events=events):
                result, _, _ = self.run_events(events)
                self.assertIsNotNone(result['reason'])
                self.assertEqual(result['completed_events'], [])

    def test_stage_failure_preserves_only_prior_completion(self):
        def events(paths):
            return self.ordered(paths)[:3] + [{'event': 'stage_failed', 'stage': '002',
                                              'invocation_id': paths.invocation_id}]
        result, _, _ = self.run_events(events)
        self.assertIn('Stage 002 failed', result['reason'])
        self.assertEqual(len(result['completed_events']), 1)

    def test_rss_breach_is_failure(self):
        result, _, _ = self.run_events(self.ordered, rss=11 * supervisor.GIB)
        self.assertIn('RSS', result['reason'])
        self.assertEqual(result['peak_rss_bytes'], 11 * supervisor.GIB)

    def test_interrupt_reports_cleanup_enumeration_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
            (paths.root / 'logs').mkdir(parents=True)
            child = Mock(pid=123, stdout=io.StringIO(''))
            child.poll.return_value = None
            with patch.object(supervisor.subprocess, 'Popen', return_value=child), \
                 patch.object(supervisor.psutil, 'virtual_memory') as memory, \
                 patch.object(supervisor.shutil, 'disk_usage') as disk, \
                 patch.object(supervisor.psutil, 'Process', side_effect=RuntimeError('denied')), \
                 patch.object(supervisor.psutil, 'wait_procs', return_value=([], [])):
                memory.side_effect = [Mock(available=4 * supervisor.GIB), KeyboardInterrupt()]
                disk.return_value.free = 25 * supervisor.GIB
                result = supervisor.supervise(['worker'], root=root, paths=paths, stream=io.StringIO())
            self.assertEqual(result['reason'], 'Interrupted by user')
            self.assertTrue(any('enumeration failed' in error for error in result['cleanup_errors']))

    def test_observed_breach_survives_later_zero_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            paths = InvocationPaths(root / 'artifacts/full_pipeline', 'a' * 32)
            (paths.root / 'logs').mkdir(parents=True)
            child = Mock(pid=123, stdout=io.StringIO(''))
            child.poll.side_effect = [None, 0, 0, 0]
            process = Mock(pid=123)
            process.children.return_value = []
            process.create_time.return_value = 12
            process.memory_info.return_value.rss = 11 * supervisor.GIB
            with patch.object(supervisor.subprocess, 'Popen', return_value=child), \
                 patch.object(supervisor.psutil, 'virtual_memory') as memory, \
                 patch.object(supervisor.shutil, 'disk_usage') as disk, \
                 patch.object(supervisor.psutil, 'Process', return_value=process), \
                 patch.object(supervisor.psutil, 'wait_procs', return_value=([], [])):
                memory.return_value.available = 4 * supervisor.GIB
                disk.return_value.free = 25 * supervisor.GIB
                result = supervisor.supervise(['worker'], root=root, paths=paths, stream=io.StringIO())
            self.assertEqual(result['exit_code'], 0)
            self.assertIn('RSS', result['reason'])
