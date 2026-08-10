from app.embedding_service import EmbeddingService


def test_embedding_service_creates_vector():
    service = EmbeddingService()

    embedding = service.encode("Apple technology")

    assert embedding is not None
    assert len(embedding) == 384