import re

import numpy as np


def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)

    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)

    if denominator == 0:
        return 0.0

    return float(np.dot(vector_a, vector_b) / denominator)


def normalize_text(text):
    """
    Normalizes text for exact text matching.

    Converts different whitespace characters and line breaks
    into a single space and makes comparison case-insensitive.
    """
    return re.sub(r"\s+", " ", text).strip().casefold()


def semantic_search(
    chunks,
    query,
    embedding_service,
    chunk_embeddings,
    top_k=5,
    min_score=0.0,
):
    normalized_query = normalize_text(query)

    query_embedding = embedding_service.encode(query)

    results_by_text = {}

    for chunk, chunk_embedding in zip(chunks, chunk_embeddings):
        text = chunk["text"]
        normalized_text = normalize_text(text)

        # Exact text match.
        # This bypasses the semantic similarity threshold.
        exact_match = (
            normalized_query
            and normalized_query in normalized_text
        )

        score = cosine_similarity(
            query_embedding,
            chunk_embedding,
        )

        # Keep a chunk if:
        # 1. the query text appears directly in the chunk, OR
        # 2. the semantic similarity is high enough.
        if not exact_match and score < min_score:
            continue

        result = {
            "document": chunk.get("document"),
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": text,
            "score": score,
        }

        existing = results_by_text.get(normalized_text)

        if existing is None or score > existing["score"]:
            results_by_text[normalized_text] = result

    results = list(results_by_text.values())

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:top_k]