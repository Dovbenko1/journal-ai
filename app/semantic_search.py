
import numpy as np


def cosine_similarity(vector_a, vector_b):
    vector_a = np.array(vector_a)
    vector_b = np.array(vector_b)

    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)

    if denominator == 0:
        return 0.0

    return float(np.dot(vector_a, vector_b) / denominator)


def semantic_search(
    chunks,
    query,
    embedding_service,
    top_k=5,
    min_score=0.45,
):
    query_embedding = embedding_service.encode(query)

    texts = [chunk["text"] for chunk in chunks]

    chunk_embeddings = embedding_service.encode_many(texts)

    results = []

    for chunk, chunk_embedding in zip(chunks, chunk_embeddings):
        score = cosine_similarity(
            query_embedding,
            chunk_embedding,
        )

        if score >= min_score:
            results.append({
                "chunk_id": chunk["chunk_id"],
                "page": chunk["page"],
                "text": chunk["text"],
                "score": score,
            })

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results[:top_k]