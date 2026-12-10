import unittest
from pathlib import Path

from stage3_comparison.registry import DECLARATIONS, resolve_configurations


ROOT = Path(__file__).resolve().parents[2]


class RegistryTests(unittest.TestCase):
    def test_seven_fixed_variants_resolve_from_their_references(self):
        resolved = resolve_configurations(ROOT)
        self.assertEqual(len(resolved), 7)
        self.assertEqual(set(resolved), set(DECLARATIONS))
        self.assertEqual(resolved['rf_depth20_003']['params']['n_estimators'], 100)
        self.assertEqual(resolved['knn_distance_003']['params']['n_neighbors'], 5)
        xgb = resolved['xgb_300_lr005_depth2_003']['params']
        self.assertEqual((xgb['n_estimators'], xgb['learning_rate'], xgb['max_depth']), (300, 0.05, 2))

    def test_declarations_are_immutable(self):
        with self.assertRaises(TypeError):
            DECLARATIONS['rf_depth20_003'] = None


if __name__ == '__main__':
    unittest.main()
