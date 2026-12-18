
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_MATRIX = np.array([
    [5, 5, 4, 5], [5, 5, 3, 0], [5, 5, 5, 5],
    [5, 0, 2, 0], [0, 5, 1, 0],
], dtype=float)


def parse_matrix_text(text):
    try:
        rows = [[float(v) for v in line.replace(',', ' ').replace(';', ' ').split()]
                for line in text.splitlines() if line.strip()]
        matrix = np.array(rows, dtype=float)
    except ValueError as error:
        raise ValueError('Нужна прямоугольная числовая матрица без заголовков.') from error
    validate_matrix(matrix)
    return matrix


def validate_matrix(matrix):
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError('Нужен хотя бы один товар и один пользователь.')
    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 5)):
        raise ValueError('Все оценки должны быть конечными числами от 0 до 5.')


def nonzero_mean(matrix, axis):
    counts = np.count_nonzero(matrix, axis=axis)
    return np.divide(matrix.sum(axis=axis), counts,
                     out=np.full(counts.shape, np.nan), where=counts != 0)


@dataclass
class Result:
    matrix: np.ndarray
    similarities: np.ndarray
    user_means: np.ndarray
    product_means: np.ndarray
    popular: int | None
    decisions: list[dict]
    decision_rule: str
    rating_limit: float


def recommend(matrix, method='top', count=1, similarity_limit=.8,
              decision_rule='mean', rating_limit=4.5):
    source = np.array(matrix, dtype=float, copy=True)
    validate_matrix(source)
    if method not in ('top', 'threshold') or decision_rule not in ('mean', 'threshold'):
        raise ValueError('Неизвестный способ отбора или правило рекомендации.')
    if not np.isfinite(count) or count < 1 or int(count) != count:
        raise ValueError('N должно быть положительным целым числом.')
    if not np.isfinite(similarity_limit) or not 0 <= similarity_limit <= 1:
        raise ValueError('Порог сходства должен быть от 0 до 1.')
    if not np.isfinite(rating_limit) or not 0 <= rating_limit <= 5:
        raise ValueError('Порог прогноза должен быть от 0 до 5.')
    norms = np.linalg.norm(source, axis=0)
    divisor = np.outer(norms, norms)
    similarities = np.divide(source.T @ source, divisor,
                             out=np.zeros_like(divisor), where=divisor != 0)
    similarities = np.clip(similarities, 0, 1)
    # Диагональ не участвует в выборе соседей, как в матрице задания.
    np.fill_diagonal(similarities, 0)
    user_means = nonzero_mean(source, 0)
    product_means = nonzero_mean(source, 1)
    rated = np.flatnonzero(~np.isnan(product_means))
    popular = int(rated[np.argmax(product_means[rated])]) if len(rated) else None
    decisions = []
    for user in range(source.shape[1]):
        if np.isnan(user_means[user]):
            decisions.append(dict(user=user, product=popular, new=True, prediction=None,
                                  recommend=popular is not None,
                                  message='По популярности' if popular is not None else 'Нет оценённых товаров'))
            continue
        for product in np.flatnonzero(source[:, user] == 0):
            candidates = [int(u) for u in np.flatnonzero(source[product] > 0) if u != user]
            neighbours = sorted(candidates, key=lambda u: (-similarities[user, u], u))
            if method == 'threshold':
                neighbours = [u for u in neighbours if similarities[user, u] >= similarity_limit]
            else:
                neighbours = neighbours[:int(count)]
            weights = similarities[user, neighbours]
            ratings = source[product, neighbours]
            baseline = user_means[neighbours]
            contributions = (ratings - baseline) * weights
            numerator = float(contributions.sum())
            denominator = float(np.abs(weights).sum())
            prediction = float(user_means[user] + numerator / denominator) if denominator > 0 else None
            accepted = prediction is not None and (prediction >= user_means[user]
                       if decision_rule == 'mean' else prediction > rating_limit)
            message = ('Рекомендуем' if accepted else 'Не рекомендуем') if prediction is not None else (
                'Нет подходящих соседей' if not neighbours else 'Сумма сходств равна нулю')
            decisions.append(dict(user=user, product=int(product), new=False, prediction=prediction,
                                  recommend=accepted, message=message, candidates=candidates,
                                  neighbours=neighbours, ratings=ratings, weights=weights,
                                  baseline=baseline, contributions=contributions,
                                  numerator=numerator, denominator=denominator))
    return Result(source, similarities, user_means, product_means, popular, decisions,
                  decision_rule, rating_limit)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', type=Path)
    parser.add_argument('--count', type=int, default=1)
    args = parser.parse_args()
    matrix = parse_matrix_text(args.file.read_text(encoding='utf-8-sig')) if args.file else DEFAULT_MATRIX
    result = recommend(matrix, count=args.count)
    for row in result.decisions:
        product = '—' if row['product'] is None else f"P{row['product'] + 1}"
        print(f"U{row['user'] + 1} / {product}: {row['prediction']} · {row['message']}")


if __name__ == '__main__':
    main()
