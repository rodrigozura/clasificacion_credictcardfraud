"""Contracts for the classical split-chain diagnostic."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from bart_diagnostics import split_rhat


class SplitRhatTests(unittest.TestCase):
    def test_independent_chains_are_near_one(self):
        draws = np.random.default_rng(42).normal(size=(3, 4, 1000))
        values = split_rhat(draws)
        self.assertTrue(all(0.98 < value < 1.02 for value in values))

    def test_separated_chains_show_problem(self):
        draws = np.random.default_rng(43).normal(size=(1, 4, 100))
        draws[:, 0, :] += 10
        self.assertGreater(split_rhat(draws)[0], 1.01)

    def test_constant_nonfinite_and_short_are_unavailable(self):
        self.assertIsNone(split_rhat(np.ones((1, 4, 10)))[0])
        draws = np.ones((1, 4, 10))
        draws[0, 0, 0] = np.nan
        self.assertIsNone(split_rhat(draws)[0])
        self.assertIsNone(split_rhat(np.ones((1, 2, 3)))[0])
        with self.assertRaises(ValueError):
            split_rhat(np.ones((4, 10)))
