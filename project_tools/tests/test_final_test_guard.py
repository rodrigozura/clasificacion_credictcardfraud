"""Synthetic guard tests; no real worker is launched."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from project_tools.final_test import guard


class GuardTests(unittest.TestCase):
    def run_guard(self, child, resources=None, sample=None, clock=None):
        clock = clock or Mock(side_effect=[0, 0, 1, 2, 3, 4, 5, 6, 7, 8])
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(guard.subprocess, 'Popen', return_value=child) as popen, \
             patch.object(guard, '_resources', side_effect=resources or [(4*guard.GIB, 21*guard.GIB)]*8), \
             patch.object(guard, '_sample', side_effect=sample or [(1, {})]*8), \
             patch.object(guard.time, 'sleep'):
            result = guard.run_guarded(['worker'], root=directory, run_dir=Path(directory),
                                       env={}, stream=io.StringIO(), clock=clock, interval=0.1)
            return result, popen.call_count

    def test_clean_exit_is_only_guard_evidence(self):
        child = Mock(pid=123, poll=Mock(side_effect=[None, 0]))
        result, count = self.run_guard(child)
        self.assertIsNone(result['reason'])
        self.assertEqual(result['exit_code'], 0)
        self.assertGreater(result['remaining_seconds'], 0)
        self.assertNotIn('completed', result)
        self.assertEqual(count, 1)

    def test_prechecks_prevent_spawn(self):
        for resources in [[(guard.GIB, 21*guard.GIB)], [(4*guard.GIB, guard.GIB)]]:
            result, count = self.run_guard(Mock(), resources=resources)
            self.assertIsNotNone(result['reason'])
            self.assertEqual(count, 0)

    def test_rss_breach_is_not_erased_by_late_zero(self):
        child = Mock(pid=123, poll=Mock(return_value=0))
        child.poll.side_effect = [None, 0, 0]
        with patch.object(guard, '_stop'):
            result, count = self.run_guard(child, sample=[(11*guard.GIB, {})])
        self.assertIn('RSS', result['reason'])
        self.assertEqual(count, 1)

    def test_nonzero_worker_fails_without_retry(self):
        result, count = self.run_guard(Mock(pid=123, poll=Mock(return_value=7)))
        self.assertIn('7', result['reason'])
        self.assertEqual(count, 1)

    def test_interrupt_stops_owned_worker(self):
        child = Mock(pid=123, poll=Mock(side_effect=[KeyboardInterrupt(), None]))
        with patch.object(guard, '_stop') as stop:
            result, _ = self.run_guard(child)
        self.assertEqual(result['exit_code'], 130)
        stop.assert_called_once()

    def test_deadline_is_not_reset(self):
        child = Mock(pid=123, poll=Mock(return_value=None))
        with patch.object(guard, '_stop'):
            result, _ = self.run_guard(child, clock=Mock(side_effect=[0, 3601, 3602]))
        self.assertIn('timeout', result['reason'].lower())
        self.assertEqual(result['remaining_seconds'], 0)

    def test_monitor_permission_error_is_failure(self):
        child = Mock(pid=123, poll=Mock(return_value=None))
        with patch.object(guard, '_stop'):
            result, count = self.run_guard(child, sample=[guard.psutil.AccessDenied(123)])
        self.assertIn('AccessDenied', result['reason'])
        self.assertEqual(count, 1)

    def test_disappearing_worker_after_exit_is_normal(self):
        child = Mock(pid=123, poll=Mock(side_effect=[None, 0, 0]))
        result, _ = self.run_guard(child, sample=[guard.psutil.NoSuchProcess(123)])
        self.assertIsNone(result['reason'])
        self.assertEqual(result['exit_code'], 0)

    def test_cleanup_enumeration_failure_is_reported(self):
        child = Mock(pid=123, poll=Mock(return_value=None))
        errors = []
        with patch.object(guard.psutil, 'Process', side_effect=guard.psutil.AccessDenied(123)), \
             patch.object(guard.psutil, 'wait_procs', return_value=([], [])):
            guard._stop(child, {}, errors)
        self.assertTrue(any('enumeration failed' in error for error in errors))
        child.terminate.assert_called_once()
