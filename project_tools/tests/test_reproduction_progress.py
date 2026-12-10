import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from project_tools.reproduction.progress import configuration


class ConfigurationProgressTests(unittest.TestCase):
    def test_original_engine_reports_failed_active_configuration(self):
        import sys
        root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root / 'scripts'))
        try:
            from scripts import train_comparison
            events = []
            def fail(*args, **kwargs):
                iterator = kwargs['configuration_iterator']
                next(iterator)
                raise RuntimeError('fit failed')
            with patch.object(train_comparison, '_run_comparison', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'fit failed'):
                    train_comparison.run_comparison(None, None, None, {'a': {'algorithm': 'tree'}}, {},
                                                    progress_callback=events.append)
            self.assertEqual([e['event'] for e in events], ['configuration_started', 'configuration_failed'])
        finally:
            sys.path.remove(str(root / 'scripts'))

    def test_success_is_reported_at_actual_execution_boundaries(self):
        events = []
        with configuration(events.append, 'rf_001', 'random_forest', 2, 6):
            self.assertEqual([item['event'] for item in events], ['configuration_started'])
        self.assertEqual([item['event'] for item in events],
                         ['configuration_started', 'configuration_completed'])
        self.assertEqual(events[-1]['completed'], 2)
        self.assertEqual(events[-1]['config_id'], 'rf_001')

    def test_failure_is_reported_without_completion(self):
        events = []
        with self.assertRaisesRegex(ValueError, 'failed'):
            with configuration(events.append, 'rf_001', 'random_forest', 1, 6):
                raise ValueError('failed')
        self.assertEqual([item['event'] for item in events],
                         ['configuration_started', 'configuration_failed'])
        self.assertEqual(events[-1]['completed'], 0)

    def test_adjustment_failure_reports_real_configuration_boundary(self):
        from rf_xgb_adjustments.configurations import resolve_configurations
        from rf_xgb_adjustments.production import run_adjustments
        root = Path(__file__).resolve().parents[2]
        original = json.loads((root / 'configs/training.json').read_text(encoding='utf-8'))
        configs = resolve_configurations(original)
        events = []
        with tempfile.TemporaryDirectory() as directory:
            bundle = {'root': directory, 'configurations': configs, 'data': None, 'indices': None,
                      'provenance': {}, 'versions': {}, 'source_batch_id': 'a' * 32,
                      'reference_runs': {}}
            with (patch('rf_xgb_adjustments.production._source_check'),
                  patch('rf_xgb_adjustments.production.record_configuration', side_effect=RuntimeError('fit failed'))):
                with self.assertRaisesRegex(RuntimeError, 'fit failed'):
                    run_adjustments(bundle, output_root=directory, tracker=object(), progress_callback=events.append)
        self.assertEqual([event['event'] for event in events],
                         ['configuration_started', 'configuration_failed'])
        self.assertEqual(events[0]['config_id'], next(iter(configs)))
