"""ДЗ 5: прогноз предпочтений по сходству товаров (ITEM-BASED)."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


DEFAULT_MATRIX = np.array([
    [5, 5, 4, 5, 4],
    [5, 5, 3, 0, 3],
    [5, 5, 5, 5, 0],
    [5, 0, 5, 5, 5],
    [0, 5, 1, 0, 2],
], dtype=float)


def validate_matrix(matrix):
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError('Нужен хотя бы один товар и один пользователь.')
    if not np.isfinite(matrix).all() or np.any((matrix < 0) | (matrix > 5)):
        raise ValueError('Все оценки должны быть конечными числами от 0 до 5.')


def parse_matrix_text(text):
    try:
        matrix = np.array([[float(v) for v in line.replace(',', ' ').replace(';', ' ').split()]
                           for line in text.splitlines() if line.strip()], dtype=float)
    except ValueError as error:
        raise ValueError('Нужна прямоугольная числовая матрица без заголовков.') from error
    validate_matrix(matrix)
    return matrix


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


def recommend(matrix, method='top', count=3, similarity_limit=.85,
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

    norms = np.linalg.norm(source, axis=1)
    divisor = np.outer(norms, norms)
    similarities = np.divide(source @ source.T, divisor,
                             out=np.zeros_like(divisor), where=divisor != 0)
    similarities = np.clip(similarities, 0, 1)
    np.fill_diagonal(similarities, 0)
    user_means = nonzero_mean(source, axis=0)
    product_means = nonzero_mean(source, axis=1)
    rated = np.flatnonzero(~np.isnan(product_means))
    popular = int(rated[np.argmax(product_means[rated])]) if rated.size else None

    # Сначала находим окружение товара; затем используем известные оценки пользователя.
    neighbourhoods = []
    for product in range(source.shape[0]):
        ordered = sorted((p for p in range(source.shape[0]) if p != product),
                         key=lambda p: (-similarities[product, p], p))
        selected = (ordered[:int(count)] if method == 'top' else
                    [p for p in ordered if similarities[product, p] >= similarity_limit])
        neighbourhoods.append(selected)

    decisions = []
    for user, mean in enumerate(user_means):
        if np.isnan(mean):
            decisions.append(dict(user=user, product=popular, new=True, prediction=None,
                                  recommend=popular is not None,
                                  message='По популярности' if popular is not None else 'Нет оценённых товаров'))
            continue
        for product in np.flatnonzero(source[:, user] == 0):
            neighbours = neighbourhoods[product]
            used = [p for p in neighbours if source[p, user] > 0 and similarities[product, p] > 0]
            weights = similarities[product, used]
            ratings = source[used, user]
            contributions = ratings * weights
            numerator = float(contributions.sum())
            denominator = float(np.abs(weights).sum())
            # Среднее положительных весов лежит между известными оценками.
            # Ограничение также убирает погрешность 4.999999999999999 при всех оценках 5.
            prediction = float(np.clip(numerator / denominator, ratings.min(), ratings.max())) if denominator else None
            accepted = prediction is not None and (prediction >= mean if decision_rule == 'mean'
                                                    else prediction >= rating_limit)
            message = ('Рекомендуем' if accepted else 'Не рекомендуем') if prediction is not None else 'Нет оценённых похожих товаров'
            decisions.append(dict(user=user, product=int(product), new=False, prediction=prediction,
                                  recommend=accepted, message=message, neighbours=neighbours, used=used,
                                  ratings=ratings, weights=weights, contributions=contributions,
                                  numerator=numerator, denominator=denominator))
    return Result(source, similarities, user_means, product_means, popular, decisions,
                  decision_rule, rating_limit)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', type=Path)
    parser.add_argument('--count', type=int, default=3)
    parser.add_argument('--similarity-limit', type=float, help='Вместо Top-N использовать порог сходства.')
    parser.add_argument('--rating-limit', type=float, help='Рекомендовать при прогнозе не ниже порога.')
    args = parser.parse_args()
    matrix = parse_matrix_text(args.file.read_text(encoding='utf-8-sig')) if args.file else DEFAULT_MATRIX
    result = recommend(matrix, count=args.count,
                       method='threshold' if args.similarity_limit is not None else 'top',
                       similarity_limit=args.similarity_limit if args.similarity_limit is not None else .85,
                       decision_rule='threshold' if args.rating_limit is not None else 'mean',
                       rating_limit=args.rating_limit if args.rating_limit is not None else 4.5)
    for row in result.decisions:
        product = '—' if row['product'] is None else f"P{row['product'] + 1}"
        prediction = '—' if row['prediction'] is None else f"{row['prediction']:.4f}"
        print(f"U{row['user'] + 1} / {product}: {prediction} · {row['message']}")


if __name__ == '__main__':
    main()
