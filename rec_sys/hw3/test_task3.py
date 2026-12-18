import unittest

import numpy as np

from task3 import DEFAULT_MATRIX, encode_sparse, parse_matrix_text, prepare_matrix


class SparseMatrixTests(unittest.TestCase):
    def test_assignment_filter(self):
        result = prepare_matrix(DEFAULT_MATRIX)
        np.testing.assert_allclose(result.means, [4.75, 5, 4.5, 3.5, 0, 3.75])
        np.testing.assert_array_equal(result.product_indices, [0, 1, 2])
        np.testing.assert_array_equal(result.user_indices, [0, 1, 2, 4])
        np.testing.assert_array_equal(result.matrix, [[5, 4, 5, 5], [5, 5, 5, 5], [5, 4, 4, 5]])

    def test_picture_storage_arrays(self):
        matrix = np.array([
            [1, 0, 0, 0, 2, 0], [0, 0, 3, 4, 0, 0], [0, 0, 0, 0, 0, 0],
            [0, 0, 0, 8, 0, 5], [0, 0, 0, 0, 0, 0], [0, 7, 1, 0, 0, 6],
        ])
        sparse = encode_sparse(matrix)
        np.testing.assert_array_equal(sparse.values, [1, 2, 3, 4, 8, 5, 7, 1, 6])
        np.testing.assert_array_equal(sparse.rows, [0, 0, 1, 1, 3, 3, 5, 5, 5])
        np.testing.assert_array_equal(sparse.columns, [0, 4, 2, 3, 3, 5, 1, 2, 5])
        np.testing.assert_array_equal(sparse.row_index, [0, 2, 4, 4, 6, 6, 9])
        np.testing.assert_array_equal(sparse.ell_values,
                                      [[1, 2, 0], [3, 4, 0], [0, 0, 0],
                                       [8, 5, 0], [0, 0, 0], [7, 1, 6]])
        np.testing.assert_array_equal(sparse.ell_columns,
                                      [[0, 4, 0], [2, 3, 0], [0, 0, 0],
                                       [3, 5, 0], [0, 0, 0], [1, 2, 5]])

    def test_roundtrip_all_formats(self):
        rng = np.random.default_rng(42)
        for shape in [(1, 1), (3, 8), (8, 3), (0, 0), (3, 0), (0, 3)]:
            matrix = rng.integers(0, 6, size=shape).astype(float)
            matrix[matrix < 3] = 0
            sparse = encode_sparse(matrix)
            coo, csr, ell = [np.zeros(shape) for _ in range(3)]
            coo[sparse.rows, sparse.columns] = sparse.values
            for i in range(shape[0]):
                start, end = sparse.row_index[i:i + 2]
                csr[i, sparse.columns[start:end]] = sparse.values[start:end]
                mask = sparse.ell_values[i] != 0
                ell[i, sparse.ell_columns[i, mask]] = sparse.ell_values[i, mask]
            for reconstructed in (coo, csr, ell):
                np.testing.assert_array_equal(reconstructed, matrix)

    def test_threshold_and_newly_inactive_user(self):
        result = prepare_matrix([[4, 0, 0], [0, 3, 0]], 4)
        np.testing.assert_array_equal(result.matrix, [[4]])
        np.testing.assert_array_equal(result.user_indices, [0])
        result = prepare_matrix([[0, 0], [0, 1]], 0)
        np.testing.assert_array_equal(result.product_indices, [1])
        result = prepare_matrix([[1, 0]], 5)
        self.assertEqual(result.matrix.shape, (0, 0))
        np.testing.assert_array_equal(result.sparse.row_index, [0])
        self.assertEqual(result.sparse.ell_values.shape, (0, 0))
        self.assertEqual(prepare_matrix(np.zeros((2, 3)), 0).matrix.shape, (0, 0))

    def test_inputs_and_result_do_not_share_memory(self):
        source = DEFAULT_MATRIX.copy()
        result = prepare_matrix(source)
        source[:] = 0
        np.testing.assert_array_equal(result.initial_matrix, DEFAULT_MATRIX)
        self.assertFalse(np.shares_memory(result.initial_matrix, result.matrix))

    def test_text_and_invalid_inputs(self):
        np.testing.assert_array_equal(parse_matrix_text("5,4;0\n\n3\t2 1"), [[5, 4, 0], [3, 2, 1]])
        for text in ["", "1 2\n3", "U1 U2"]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_matrix_text(text)
        for matrix in [[], [[1], [2, 3]], [[-1]], [[6]], [[np.nan]], [[np.inf]], [1, 2]]:
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                prepare_matrix(matrix)
        for threshold in [-1, 6, np.nan, np.inf]:
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                prepare_matrix(DEFAULT_MATRIX, threshold)


if __name__ == "__main__":
    unittest.main()
