"""
Метрики качества поиска (retrieval) для RAG.

Результат поиска считается правильным, если найденный фрагмент лежит
на одной из страниц, где по разметке находится ответ.

- Hit@k  — доля вопросов, для которых правильный фрагмент есть среди
           первых k результатов.
- MRR@k  — среднее значение 1/rank первого правильного результата
           (0, если в первых k результатах его нет). Учитывает не только
           факт нахождения, но и то, насколько высоко стоит ответ.
"""


def first_relevant_rank(results, expected_pages, k):
    """Позиция (с 1) первого результата с нужной страницей или None."""

    expected = set(expected_pages)

    for rank, result in enumerate(results[:k], start=1):
        if result["page"] in expected:
            return rank

    return None


def hit_at_k(results, expected_pages, k):
    return 1.0 if first_relevant_rank(results, expected_pages, k) else 0.0


def reciprocal_rank(results, expected_pages, k):
    rank = first_relevant_rank(results, expected_pages, k)

    return 1.0 / rank if rank else 0.0


def mean(values):
    values = list(values)

    return sum(values) / len(values) if values else 0.0
