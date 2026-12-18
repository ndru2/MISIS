import math
import unittest

import numpy as np

from task5 import DEFAULT_MATRIX, parse_matrix_text, recommend


class ItemRecommendationTests(unittest.TestCase):
    def test_excel_and_independent_formula(self):
        result = recommend(DEFAULT_MATRIX)
        self.assertEqual(result.similarities.shape, (5, 5))
        self.assertTrue(np.all(np.diag(result.similarities) == 0))
        self.assertEqual(result.popular, 2)
        self.assertEqual(len(result.decisions), 5)
        row = next(r for r in result.decisions if r['user'] == 4 and r['product'] == 2)
        scores = []
        for p in (0, 1, 3, 4):
            a, b = DEFAULT_MATRIX[2], DEFAULT_MATRIX[p]
            score = sum(x*y for x, y in zip(a, b)) / math.sqrt(sum(a*a) * sum(b*b))
            scores.append((p, score))
        selected = sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:3]
        expected = sum(DEFAULT_MATRIX[p, 4] * score for p, score in selected) / sum(s for _, s in selected)
        self.assertAlmostEqual(row['prediction'], expected)
        self.assertEqual(row['neighbours'], [p for p, _ in selected])
        self.assertTrue(row['recommend'])
        self.assertTrue(all(r['prediction'] == 5 for r in result.decisions if r['user'] != 4))
        self.assertTrue(all(r['recommend'] for r in result.decisions))

    def test_neighbours_are_selected_before_filtering_missing_ratings(self):
        row = recommend([[0, 5, 5], [0, 5, 5], [4, 1, 1]], count=1).decisions[0]
        self.assertEqual(row['neighbours'], [1])
        self.assertEqual(row['used'], [])
        self.assertIsNone(row['prediction'])
        row = recommend([[0, 5, 5], [0, 5, 5], [4, 1, 1]], count=2).decisions[0]
        self.assertEqual(row['used'], [2])
        self.assertEqual(row['prediction'], 4)

    def test_threshold_boundaries_and_no_self_neighbour(self):
        matrix = [[0, 5], [4, 5]]
        score = 5 / math.sqrt(41)
        row = recommend(matrix, method='threshold', similarity_limit=score).decisions[0]
        self.assertEqual(row['neighbours'], [1])
        self.assertEqual(row['prediction'], 4)
        self.assertTrue(row['recommend'])
        row = recommend(matrix, decision_rule='threshold', rating_limit=4).decisions[0]
        self.assertTrue(row['recommend'])
        row = recommend(matrix, method='threshold', similarity_limit=1).decisions[0]
        self.assertIsNone(row['prediction'])

    def test_cold_start_empty_and_fully_rated(self):
        result = recommend(np.column_stack((DEFAULT_MATRIX, np.zeros(5))))
        self.assertTrue(result.decisions[-1]['new'])
        self.assertEqual(result.decisions[-1]['product'], 2)
        self.assertIsNone(result.decisions[-1]['prediction'])
        empty = recommend(np.zeros((2, 3)))
        self.assertIsNone(empty.popular)
        self.assertTrue(all(not r['recommend'] for r in empty.decisions))
        self.assertEqual(recommend([[5, 4], [3, 2]]).decisions, [])
        self.assertIsNone(recommend([[0, 5], [4, 0]]).decisions[0]['prediction'])
        self.assertIsNone(recommend([[5], [0]]).decisions[0]['prediction'])

    def test_ties_validation_and_source_preservation(self):
        matrix = np.array([[0, 5], [4, 5], [4, 5.]])
        original = matrix.copy()
        result = recommend(matrix, count=1)
        self.assertEqual(result.decisions[0]['neighbours'], [1])
        np.testing.assert_array_equal(matrix, original)
        self.assertEqual(parse_matrix_text('5;0\n3;4').shape, (2, 2))
        for text in ('', '1 2\n3', 'nan', 'inf', '-1', '6', 'abc'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_matrix_text(text)
        for options in ({'count': 0}, {'count': 1.5}, {'similarity_limit': np.nan},
                        {'rating_limit': 6}, {'method': 'unknown'}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                recommend(DEFAULT_MATRIX, **options)


if __name__ == '__main__':
    unittest.main()
