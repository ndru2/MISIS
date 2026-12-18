from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_MATRIX = np.array([
    [5, 4, 5, 0, 5],
    [5, 5, 5, 0, 5],
    [5, 4, 4, 0, 5],
    [4, 3, 4, 0, 3],
    [0, 0, 0, 0, 0],
    [4, 5, 5, 0, 1],
])


@dataclass(frozen=True)
class SparseFormats:
    shape: tuple[int, int]
    values: np.ndarray
    rows: np.ndarray
    columns: np.ndarray
    row_index: np.ndarray
    ell_values: np.ndarray
    ell_columns: np.ndarray


@dataclass(frozen=True)
class PreparationResult:
    initial_matrix: np.ndarray
    means: np.ndarray
    product_indices: np.ndarray
    user_indices: np.ndarray
    matrix: np.ndarray
    sparse: SparseFormats
    threshold: float


def parse_matrix_text(text: str) -> np.ndarray:
    rows = []
    for line in text.splitlines():
        if line.strip():
            try:
                rows.append([float(v) for v in line.replace(",", " ").replace(";", " ").split()])
            except ValueError as error:
                raise ValueError("Файл должен содержать только числовую матрицу без заголовков.") from error
    if not rows:
        raise ValueError("Файл не содержит данных.")
    if len({len(row) for row in rows}) != 1:
        raise ValueError("Во всех строках должно быть одинаковое количество значений.")
    return np.array(rows, dtype=float)


def validate_matrix(matrix: np.ndarray) -> None:
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("Матрица должна содержать хотя бы один товар и одного пользователя.")
    if not np.isfinite(matrix).all():
        raise ValueError("Матрица содержит пустые или нечисловые значения.")
    if np.any((matrix < 0) | (matrix > 5)):
        raise ValueError("Рейтинги должны находиться в диапазоне от 0 до 5.")


def encode_sparse(matrix) -> SparseFormats:
    source = np.array(matrix, dtype=float, copy=True)
    if source.ndim != 2 or not np.isfinite(source).all():
        raise ValueError("Ожидается двумерная матрица конечных чисел.")
    rows, columns = np.nonzero(source)
    values = source[rows, columns]
    counts = np.count_nonzero(source, axis=1)
    row_index = np.concatenate(([0], np.cumsum(counts)))
    width = int(counts.max()) if counts.size else 0
    ell_values = np.zeros((source.shape[0], width))
    ell_columns = np.zeros((source.shape[0], width), dtype=int)
    for row, count in enumerate(counts):
        start, end = row_index[row:row + 2]
        ell_values[row, :count] = values[start:end]
        ell_columns[row, :count] = columns[start:end]
    return SparseFormats(source.shape, values, rows, columns, row_index,
                         ell_values, ell_columns)


def prepare_matrix(matrix, threshold: float = 4.) -> PreparationResult:
    source = np.array(matrix, dtype=float, copy=True)
    validate_matrix(source)
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 5:
        raise ValueError("Порог среднего рейтинга должен быть от 0 до 5.")
    counts = np.count_nonzero(source, axis=1)
    means = np.divide(source.sum(axis=1), counts,
                      out=np.zeros(source.shape[0]), where=counts != 0)
    products = np.flatnonzero((counts > 0) & (means >= threshold))
    users = np.flatnonzero(np.any(source[products] != 0, axis=0))
    filtered = source[np.ix_(products, users)].copy()
    return PreparationResult(source, means, products, users, filtered,
                             encode_sparse(filtered), threshold)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="Матрица в TXT/CSV")
    parser.add_argument("--threshold", type=float, default=4.)
    args = parser.parse_args()
    matrix = parse_matrix_text(args.file.read_text(encoding="utf-8-sig")) if args.file else DEFAULT_MATRIX
    result = prepare_matrix(matrix, args.threshold)
    print("Товары:", [f"P{i + 1}" for i in result.product_indices])
    print("Пользователи:", [f"U{i + 1}" for i in result.user_indices])
    print("Матрица предпочтений 1:\n", result.matrix)
    print("COO: Value =", result.sparse.values, "Row =", result.sparse.rows,
          "Col =", result.sparse.columns)
    print("CSR: Value =", result.sparse.values, "Col =", result.sparse.columns,
          "RowIndex =", result.sparse.row_index)
    print("ELLPACK: Value =\n", result.sparse.ell_values,
          "\nColumn =\n", result.sparse.ell_columns)


if __name__ == "__main__":
    main()
