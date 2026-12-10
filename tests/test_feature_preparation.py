import unittest

import numpy as np
import pandas as pd

from scripts.prepare_features import FEATURES, select_features, prepare_fold


def fixture():
    data = pd.DataFrame({name: np.arange(24, dtype=float) for name in FEATURES})
    data['V1'] = 5.0
    data['Class'] = np.arange(24) % 2
    indices = pd.DataFrame({'row_index': np.arange(24),
                            'partition': ['development'] * 20 + ['test'] * 4,
                            'validation_fold': [i % 5 for i in range(20)] + [-1] * 4,
                            'group_id': np.arange(24)})
    return data, indices


class FeaturePreparationTests(unittest.TestCase):
    def test_exact_features_and_target_separate(self):
        data, _ = fixture()
        data['group_id'] = 99
        x, y = select_features(data)
        self.assertEqual(list(x.columns), ['Time'] + [f'V{i}' for i in range(1, 29)] + ['Amount'])
        self.assertNotIn('Class', x.columns)
        pd.testing.assert_series_equal(y, data['Class'])

    def test_training_only_and_extreme_validation_test(self):
        data, indices = fixture()
        baseline = prepare_fold(data, indices, 0)
        changed = data.copy()
        changed.loc[(indices.validation_fold == 0) | (indices.partition == 'test'), 'Time'] = 1e12
        result = prepare_fold(changed, indices, 0)
        np.testing.assert_allclose(baseline['scaler'].mean_, result['scaler'].mean_)
        training = indices[(indices.partition == 'development') & (indices.validation_fold != 0)].row_index
        self.assertEqual(result['scaler'].n_samples_seen_, len(training))
        np.testing.assert_allclose(result['scaler'].mean_, data.iloc[training][FEATURES].mean().to_numpy())
        self.assertGreater(result['validation']['Time'].max(), 1)

    def test_alignment_fresh_scalers_and_constant(self):
        data, indices = fixture()
        first = prepare_fold(data, indices, 0)
        second = prepare_fold(data, indices, 1)
        self.assertIsNot(first['scaler'], second['scaler'])
        for role in ['training', 'validation']:
            rows = first[role].index
            pd.testing.assert_series_equal(first[role + '_target'], data.loc[rows, 'Class'])
            self.assertEqual(list(first[role].columns), FEATURES)
            self.assertEqual(len(rows), len(set(rows)))
            self.assertTrue(np.isfinite(first[role].to_numpy()).all())
            self.assertTrue((first[role]['V1'] == 0).all())
        self.assertEqual(first['scaler'].scale_[1], 1)
        self.assertEqual(len(first['training']) + len(first['validation']), 20)
        self.assertFalse(set(first['training'].index) & set(indices.loc[indices.partition == 'test', 'row_index']))

    def test_invalid_inputs_rejected(self):
        data, indices = fixture()
        with self.assertRaises(ValueError):
            select_features(data.drop(columns=['Amount']))
        with self.assertRaises(ValueError):
            prepare_fold(data, indices, 8)
        bad = data.copy()
        bad.loc[0, 'Time'] = np.nan
        with self.assertRaises(ValueError):
            select_features(bad)
        with self.assertRaises(ValueError):
            prepare_fold(data, indices.iloc[:-1], 0)


if __name__ == '__main__':
    unittest.main()
