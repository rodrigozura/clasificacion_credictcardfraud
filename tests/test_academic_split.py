import unittest

import numpy as np
import pandas as pd

from scripts.academic_split import GROUP_COLUMNS, build_groups, make_split, validate_split


def fixture():
    rows = []
    for group in range(100):
        for repetition in range(2):
            row = {name: float(group) for name in GROUP_COLUMNS}
            row.update(Time=float(repetition * 100), Class=group % 2)
            rows.append(row)
    return pd.DataFrame(rows)


class AcademicSplitTests(unittest.TestCase):
    def test_groups_ignore_time_and_retain_both_rows(self):
        data = fixture()
        groups = build_groups(data)
        self.assertEqual(len(groups), len(data))
        self.assertEqual(groups[0], groups[1])
        changed = data.copy()
        changed['Time'] = changed['Time'] + 999
        np.testing.assert_array_equal(groups, build_groups(changed))

    def test_conflicting_target_is_not_part_of_group_key(self):
        data = fixture()
        data.loc[1, 'Class'] = 1
        with self.assertRaisesRegex(ValueError, 'conflicting'):
            build_groups(data)

    def test_coverage_group_protection_and_test_exclusion(self):
        data = fixture()
        split = make_split(data)
        validate_split(data, split)
        self.assertEqual(sorted(split.row_index.tolist()), list(range(len(data))))
        dev = split[split.partition == 'development']
        test = split[split.partition == 'test']
        self.assertTrue((test.validation_fold == -1).all())
        self.assertEqual(set(dev.validation_fold), set(range(5)))
        self.assertFalse(set(dev.group_id) & set(test.group_id))
        for fold in range(5):
            val = dev[dev.validation_fold == fold]
            train = dev[dev.validation_fold != fold]
            self.assertFalse(set(val.group_id) & set(train.group_id))
            self.assertFalse(set(val.row_index) & set(test.row_index))

    def test_seed_reproducibility(self):
        data = fixture()
        pd.testing.assert_frame_equal(make_split(data), make_split(data))

    def test_invalid_inputs_and_tampered_partition_rejected(self):
        data = fixture()
        with self.assertRaises(ValueError):
            build_groups(data.drop(columns=['Amount']))
        broken = make_split(data)
        broken.loc[0, 'row_index'] = broken.loc[1, 'row_index']
        with self.assertRaises(ValueError):
            validate_split(data, broken)


if __name__ == '__main__':
    unittest.main()
