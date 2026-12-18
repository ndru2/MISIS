import unittest

import numpy as np

from task4 import DEFAULT_MATRIX, parse_matrix_text, recommend


class RecommendationTests(unittest.TestCase):
    def test_excel_pairs_and_exclusion_of_unrated_neighbours(self):
        result = recommend(DEFAULT_MATRIX)
        rows = {(r['user'], r['product']): r for r in result.decisions}
        self.assertEqual(rows[0, 4]['prediction'], 3.)
        self.assertEqual(rows[1, 3]['prediction'], 4.)
        self.assertFalse(rows[0, 4]['recommend'])
        self.assertNotIn(3, rows[0, 4]['candidates'])
        self.assertEqual(result.popular, 2)
        self.assertTrue(np.all(np.diag(result.similarities) == 0))

    def test_formula_independent_calculation(self):
        matrix = DEFAULT_MATRIX
        result = recommend(matrix, count=2)
        row = next(r for r in result.decisions if r['user'] == 0 and r['product'] == 4)
        similarities = []
        for user in (1, 2):
            a, b = matrix[:, 0], matrix[:, user]
            similarities.append((user, sum(a * b) / (sum(a * a)**.5 * sum(b * b)**.5)))
        neighbours = sorted(similarities, key=lambda item: -item[1])[:2]
        means = {u: sum(matrix[:, u]) / sum(matrix[:, u] != 0) for u, _ in neighbours}
        expected = 5 + sum((matrix[4, u] - means[u]) * s for u, s in neighbours) / sum(s for _, s in neighbours)
        self.assertAlmostEqual(row['prediction'], expected)
        self.assertEqual(row['neighbours'], [u for u, _ in neighbours])

    def test_excel_formula_uses_each_neighbours_mean(self):
        matrix = [[5, 4], [3, 2], [0, 5]]
        row = recommend(matrix).decisions[0]
        self.assertAlmostEqual(row['prediction'], 4 + 5 - 11 / 3)

    def test_cold_start_and_missing_data(self):
        result = recommend(np.column_stack((DEFAULT_MATRIX, np.zeros(5))))
        row = result.decisions[-1]
        self.assertTrue(row['new'])
        self.assertEqual(row['product'], 2)
        self.assertTrue(row['recommend'])
        result = recommend(np.zeros((2, 3)))
        self.assertIsNone(result.popular)
        self.assertTrue(all(not r['recommend'] and r['product'] is None for r in result.decisions))

    def test_no_neighbours_and_zero_similarity(self):
        row = recommend([[5, 0], [0, 4]]).decisions[0]
        self.assertIsNone(row['prediction'])
        self.assertEqual(row['denominator'], 0)
        row = recommend(DEFAULT_MATRIX, method='threshold', similarity_limit=1).decisions[0]
        self.assertEqual(row['neighbours'], [])
        self.assertIsNone(row['prediction'])
        row = recommend([[5], [0]]).decisions[0]
        self.assertIsNone(row['prediction'])

    def test_equal_threshold_is_not_accepted_and_rated_items_are_skipped(self):
        rows = recommend(DEFAULT_MATRIX, decision_rule='threshold', rating_limit=5).decisions
        self.assertTrue(all(not r['recommend'] for r in rows))
        self.assertEqual(recommend([[5, 4], [2, 3]]).decisions, [])

    def test_input_validation(self):
        self.assertEqual(parse_matrix_text('5;0\n3;4').shape, (2, 2))
        for text in ('', '1 2\n3', 'nan', '-1', '6', 'abc'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_matrix_text(text)
        for kwargs in ({'count': 0}, {'count': 1.5}, {'similarity_limit': np.nan},
                       {'rating_limit': 6}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                recommend(DEFAULT_MATRIX, **kwargs)


if __name__ == '__main__':
    unittest.main()
