from app.semantic_search import cosine_similarity


def test_identical_vectors_have_similarity_one():
    vector = [1, 0, 0]

    result = cosine_similarity(vector, vector)

    assert result == 1.0


def test_different_vectors_have_lower_similarity():
    vector_a = [1, 0, 0]
    vector_b = [0, 1, 0]

    result = cosine_similarity(vector_a, vector_b)

    assert result == 0.0

from app.semantic_search import semantic_search


class FakeEmbeddingService:
    def encode(self, text):
        if "technology" in text:
            return [0.9, 0.1, 0]

        return [0, 1, 0]

    def encode_many(self, texts):
        return [self.encode(text) for text in texts]


def test_semantic_search_returns_sorted_results():
    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Some unrelated text",
        },
        {
            "chunk_id": 2,
            "page": 2,
            "text": "Apple technology",
        },
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
    chunks,
    "technology",
    service,
    top_k=2,
    min_score=0.0,
)

    assert len(results) == 2
    assert results[0]["chunk_id"] == 2
    assert results[0]["page"] == 2
    assert "score" in results[0]


def test_semantic_search_filters_low_score_results():
    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Apple technology",
        },
        {
            "chunk_id": 2,
            "page": 2,
            "text": "Some unrelated text",
        },
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "technology",
        service,
        top_k=5,
        min_score=0.95,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_semantic_search_filters_low_scores():
    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "High score text",
        },
        {
            "chunk_id": 2,
            "page": 2,
            "text": "Low score text",
        },
    ]
    class FakeEmbeddingService:
        def encode(self, text):
            if text == "query":
                return [1, 0, 0]

            if text == "High score text":
                return [0.9, 0.1, 0]

            return [0, 1, 0]

        def encode_many(self, texts):
            return [self.encode(text) for text in texts]


    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "query",
        service,
        top_k=5,
        min_score=0.5,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_semantic_search_uses_batch_encoding():
    class BatchEmbeddingService:
        def __init__(self):
            self.encode_called = False
            self.encode_many_called = False

        def encode(self, text):
            self.encode_called = True
            return [1, 0, 0]

        def encode_many(self, texts):
            self.encode_many_called = True
            return [[1, 0, 0] for _ in texts]

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Apple technology",
        },
        {
            "chunk_id": 2,
            "page": 2,
            "text": "Python programming",
        },
    ]

    service = BatchEmbeddingService()

    semantic_search(
        chunks,
        "technology",
        service,
    )

    assert service.encode_called
    assert service.encode_many_called