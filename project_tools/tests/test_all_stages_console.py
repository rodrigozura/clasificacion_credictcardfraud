import io
import unittest

from project_tools.all_stages.console import Progress, format_results


def row(stage='001', name='example_001'):
    return {'Stage': stage, 'Algorithm': 'example', 'CanonicalConfigID': name,
            'DisplayConfigID': name, 'Recall': .123456789, 'Precision': .3,
            'F1': .4, 'Accuracy': .9}


class ConsoleTests(unittest.TestCase):
    def test_truthful_progress_and_explicit_finish(self):
        stream = io.StringIO()
        progress = Progress(stream, isatty=False, clock=lambda: 0)
        for stage in ('001', '002', '003'):
            progress.event({'event': 'stage_started', 'stage': stage})
            progress.tick()
            progress.event({'event': 'stage_completed', 'stage': stage})
        self.assertIn('closing', stream.getvalue().lower())
        self.assertNotIn('Completed\n', stream.getvalue())
        progress.finish_success()
        self.assertIn('Completed', stream.getvalue())
        self.assertNotIn('\r', stream.getvalue())
        self.assertNotIn('\x1b', stream.getvalue())

    def test_stopped_and_order(self):
        stream = io.StringIO()
        progress = Progress(stream, isatty=True, clock=lambda: 1)
        with self.assertRaises(ValueError):
            progress.event({'event': 'stage_started', 'stage': '002'})
        progress.event({'event': 'stage_started', 'stage': '001'})
        progress.event({'event': 'stage_failed', 'stage': '001'})
        self.assertIn('Partial/Stopped', stream.getvalue())
        with self.assertRaises(ValueError):
            progress.finish_success()

    def test_table_and_validation(self):
        rows = [row(s, f'configuration_{i:02d}_{s}') for s, n in [('001', 9), ('002', 6), ('003', 7)] for i in range(n)]
        text = format_results(rows)
        self.assertEqual(sum('configuration_' in line for line in text.splitlines()), 22)
        self.assertIn('0.123457', text)
        self.assertIn('PARTIAL', format_results(rows[:1], partial=True))
        self.assertIn('No audited rows', format_results([], partial=True))
        with self.assertRaises(ValueError):
            format_results([dict(row(), F1=float('nan'))])
        with self.assertRaises(ValueError):
            format_results([row('003'), row('001')])
        with self.assertRaises(ValueError):
            format_results([{k: v for k, v in row().items() if k != 'Recall'}])
