"""
Поиск по ключевым словам (BM25) и гибридный поиск.

Семантический поиск (embeddings) хорошо находит фрагменты, близкие
по смыслу, но плохо работает с редкими точными словами: аббревиатурами,
фамилиями, номерами, терминами. BM25 — классический алгоритм
информационного поиска, который как раз учитывает точные совпадения
слов и то, насколько слово редкое в коллекции.

Гибридный поиск объединяет оба списка методом Reciprocal Rank Fusion.
"""

import math
import re
from collections import Counter

from app.semantic_search import normalize_text, semantic_search


TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return [
        token
        for token in TOKEN_PATTERN.findall(text.casefold())
        if len(token) > 1 or token.isdigit()
    ]


class BM25:
    """
    Okapi BM25.

    k1 — насколько быстро «насыщается» вклад повторяющегося слова;
    b  — насколько сильно учитывается длина фрагмента.
    """

    def __init__(self, texts, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.documents = [Counter(tokenize(text)) for text in texts]
        self.lengths = [sum(doc.values()) for doc in self.documents]
        self.average_length = (
            sum(self.lengths) / len(self.lengths) if self.lengths else 0
        )

        document_frequency = Counter()

        for document in self.documents:
            document_frequency.update(document.keys())

        total = len(self.documents)

        self.idf = {
            term: math.log(1 + (total - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def scores(self, query):
        terms = tokenize(query)
        result = []

        for document, length in zip(self.documents, self.lengths):
            score = 0.0

            for term in terms:
                frequency = document.get(term, 0)

                if not frequency:
                    continue

                normalization = self.k1 * (
                    1 - self.b + self.b * length / (self.average_length or 1)
                )

                score += self.idf[term] * (
                    frequency * (self.k1 + 1) / (frequency + normalization)
                )

            result.append(score)

        return result


def keyword_search(chunks, query, top_k=5):
    """Возвращает фрагменты с ненулевой оценкой BM25, лучшие первыми."""

    if not chunks:
        return []

    scores = BM25([chunk["text"] for chunk in chunks]).scores(query)

    ranked = sorted(
        (
            (score, chunk)
            for score, chunk in zip(scores, chunks)
            if score > 0
        ),
        key=lambda pair: pair[0],
        reverse=True,
    )

    return [
        {
            "document": chunk.get("document"),
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "bm25_score": score,
        }
        for score, chunk in ranked[:top_k]
    ]


def reciprocal_rank_fusion(result_lists, k=60):
    """
    Объединяет несколько ранжированных списков.

    Каждый результат получает сумму 1 / (k + rank) по всем спискам.
    Метод не требует приводить оценки разных алгоритмов к одной шкале —
    используются только позиции. k=60 — стандартное значение.
    """

    fused = {}

    for results in result_lists:
        for rank, result in enumerate(results, start=1):
            key = normalize_text(result["text"])
            entry = fused.setdefault(key, {**result, "rrf_score": 0.0})

            # Сохраняем оценки всех методов, которые нашли фрагмент.
            for field in ("score", "bm25_score"):
                if field in result:
                    entry[field] = result[field]

            entry["rrf_score"] += 1.0 / (k + rank)

    return sorted(
        fused.values(),
        key=lambda item: item["rrf_score"],
        reverse=True,
    )


def hybrid_search(
    chunks,
    query,
    embedding_service,
    chunk_embeddings,
    top_k=5,
    min_score=0.0,
):
    """Семантический поиск + BM25, объединённые через RRF."""

    semantic = semantic_search(
        chunks,
        query,
        embedding_service,
        chunk_embeddings,
        top_k=top_k,
        min_score=min_score,
    )

    keyword = keyword_search(chunks, query, top_k=top_k)

    return reciprocal_rank_fusion([semantic, keyword])[:top_k]
