import unittest

from project_tools.reproduction.ranking import rank_configurations


def row(identifier, algorithm, params, score):
    return {'config_id': identifier, 'algorithm': algorithm, 'params': params,
            'cv_f1_mean': score}


class RankingTests(unittest.TestCase):
    def test_deduplicates_full_parameters_and_breaks_ties_by_id(self):
        rows = [row('z', 'rf', {'depth': 2}, .8),
                row('a', 'rf', {'depth': 2}, .8),
                row('b', 'rf', {'depth': 3}, .8),
                row('c', 'knn', {'k': 3}, .7),
                row('d', 'knn', {'k': 4}, float('nan'))]
        self.assertEqual([r['config_id'] for r in rank_configurations(rows)], ['a', 'b', 'c'])

    def test_duplicate_uses_highest_finite_score(self):
        rows = [row('a', 'rf', {'depth': 2}, .6),
                row('z', 'rf', {'depth': 2}, .9),
                row('b', 'rf', {'depth': 3}, .8),
                row('c', 'knn', {'k': 3}, .7)]
        self.assertEqual([r['config_id'] for r in rank_configurations(rows)], ['z', 'b', 'c'])

    def test_insufficient_unique_finite_groups_refused(self):
        with self.assertRaises(ValueError):
            rank_configurations([row('a', 'rf', {}, .5), row('b', 'rf', {}, .6),
                                 row('c', 'knn', {}, float('inf'))])

    def test_parameter_key_order_does_not_change_identity(self):
        rows = [row('a', 'rf', {'x': 1, 'y': 2}, .8),
                row('b', 'rf', {'y': 2, 'x': 1}, .7),
                row('c', 'rf', {'x': 2}, .6), row('d', 'knn', {}, .5)]
        self.assertEqual([r['config_id'] for r in rank_configurations(rows)], ['a', 'c', 'd'])


if __name__ == '__main__':
    unittest.main()
