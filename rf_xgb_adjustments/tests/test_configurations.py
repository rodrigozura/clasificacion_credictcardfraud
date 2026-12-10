import copy
import json
import unittest
from pathlib import Path

from rf_xgb_adjustments.configurations import resolve_configurations


ROOT = Path(__file__).resolve().parents[2]


class ConfigurationTests(unittest.TestCase):
    def test_exact_presets_and_unmodified_originals(self):
        original = json.loads((ROOT / 'configs/training.json').read_text(encoding='utf-8'))
        before = copy.deepcopy(original)
        result = resolve_configurations(original)
        expected = {
            'rf_original_001': ('random_forest_001', {}),
            'rf_300_001': ('random_forest_001', {'n_estimators': 300}),
            'rf_300_depth20_leaf2_001': ('random_forest_001', {'n_estimators': 300, 'max_depth': 20, 'min_samples_leaf': 2}),
            'xgb_original_001': ('xgboost_001', {}),
            'xgb_300_lr005_001': ('xgboost_001', {'n_estimators': 300, 'learning_rate': 0.05}),
            'xgb_300_lr005_depth4_001': ('xgboost_001', {'n_estimators': 300, 'learning_rate': 0.05, 'max_depth': 4}),
        }
        self.assertEqual(set(result), set(expected))
        for name, (source, overrides) in expected.items():
            with self.subTest(name=name):
                self.assertEqual(result[name]['source_config_id'], source)
                self.assertEqual(result[name]['overrides'], overrides)
                self.assertEqual(result[name]['algorithm'], original[source]['algorithm'])
                self.assertEqual(result[name]['params'], {**original[source]['params'], **overrides})
        self.assertEqual(original, before)

    def test_rejects_unexpected_overrides(self):
        original = json.loads((ROOT / 'configs/training.json').read_text(encoding='utf-8'))
        bad = {'rf_original_001': {'source_config_id': 'random_forest_001', 'overrides': {'class_weight': 'balanced'}}}
        with self.assertRaises(ValueError):
            resolve_configurations(original, bad)


if __name__ == '__main__':
    unittest.main()
