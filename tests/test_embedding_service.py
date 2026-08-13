from app.embedding_service import EmbeddingService


def test_embedding_service_creates_vector():
    service = EmbeddingService()

    embedding = service.encode("Apple technology")

    assert embedding is not None
    assert len(embedding) == 384

def test_encode_many_returns_embeddings():
    service = EmbeddingService()

    texts = [
        "Apple technology",
        "Python programming",
        "Mobile applications",
    ]

    embeddings = service.encode_many(texts)

    assert len(embeddings) == 3
    assert len(embeddings[0]) == 384