"""Publisher safety checks; no worker or model is started by these tests."""
import io
import tempfile
import unittest
from pathlib import Path


class PublisherTests(unittest.TestCase):
    def test_guard_failure_never_publishes_even_with_worker_marker(self):
        from project_tools.all_stages.contracts import InvocationPaths
        from project_tools.all_stages.publish import finalize_run

        with tempfile.TemporaryDirectory() as temp:
            paths = InvocationPaths(Path(temp) / 'artifacts/full_pipeline', 'a' * 32)
            paths.root.mkdir(parents=True)
            marker = paths.root / 'worker_result.json'
            marker.write_text('{"status":"audited"}', encoding='utf-8')
            stream = io.StringIO()
            context = {'paths': paths, 'result_path': marker, 'nonce': 'b' * 64,
                       'guard': {'exit_code': 0, 'reason': 'Resource breach',
                                 'completed_events': []}, 'progress': None}
            result = finalize_run(context, stream=stream)
            self.assertEqual(result, 1)
            self.assertFalse((paths.root / 'complete.json').exists())
            self.assertIn('PARTIAL', stream.getvalue())

    def test_incomplete_guard_is_fail_closed(self):
        from project_tools.all_stages.contracts import InvocationPaths
        from project_tools.all_stages.publish import finalize_run

        with tempfile.TemporaryDirectory() as temp:
            paths = InvocationPaths(Path(temp) / 'artifacts/full_pipeline', 'a' * 32)
            paths.root.mkdir(parents=True)
            output = io.StringIO()
            context = {'paths': paths, 'result_path': paths.root / 'worker_result.json',
                       'nonce': 'b' * 64, 'guard': {'exit_code': 0, 'reason': None},
                       'progress': None}
            self.assertEqual(finalize_run(context, stream=output), 1)
            self.assertIn('Guard is not eligible', output.getvalue())
            self.assertFalse((paths.root / 'complete.json').exists())

    def test_interruption_returns_130(self):
        from project_tools.all_stages.contracts import InvocationPaths
        from project_tools.all_stages.publish import finalize_run

        with tempfile.TemporaryDirectory() as temp:
            paths = InvocationPaths(Path(temp) / 'artifacts/full_pipeline', 'a' * 32)
            context = {'paths': paths, 'result_path': paths.root / 'worker_result.json',
                       'guard': {'reason': 'Interrupted by user'}, 'progress': None}
            self.assertEqual(finalize_run(context, stream=io.StringIO()), 130)


if __name__ == '__main__':
    unittest.main()
