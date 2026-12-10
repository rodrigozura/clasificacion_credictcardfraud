import unittest

import pandas as pd

from rf_xgb_adjustments.production import assert_reference_identity


class ReferenceIdentityTests(unittest.TestCase):
    def test_all_identity_columns_are_required_and_match(self):
        reference = pd.DataFrame({'row_index': [1, 3], 'fold': [0, 1],
                                  'y_true': [0, 1], 'y_pred': [1, 1]})
        assert_reference_identity(reference.iloc[::-1], reference)
        for column in reference.columns:
            changed = reference.copy()
            changed.loc[0, column] += 1
            with self.subTest(column=column), self.assertRaises(ValueError):
                assert_reference_identity(changed, reference)
        with self.assertRaises(ValueError):
            assert_reference_identity(reference.iloc[:1], reference)
        with self.assertRaises(ValueError):
            assert_reference_identity(pd.concat([reference, reference.iloc[:1]]), reference)


if __name__ == '__main__':
    unittest.main()
