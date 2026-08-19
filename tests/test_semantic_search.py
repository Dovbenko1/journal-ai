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

    chunk_embeddings = service.encode_many(
    [chunk["text"] for chunk in chunks]
)

    results = semantic_search(
        chunks,
        "technology",
        service,
        chunk_embeddings,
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


    chunk_embeddings = service.encode_many(
    [chunk["text"] for chunk in chunks]
)

    results = semantic_search(
        chunks,
        "technology",
        service,
        chunk_embeddings,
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

    chunk_embeddings = service.encode_many(
    [chunk["text"] for chunk in chunks]
)

    results = semantic_search(
        chunks,
        "query",
        service,
        chunk_embeddings,
        top_k=5,
        min_score=0.5,
)

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_semantic_search_uses_provided_embeddings():
    class FakeEmbeddingService:
        def __init__(self):
            self.encode_called = False

        def encode(self, text):
            self.encode_called = True
            return [1, 0, 0]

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

    service = FakeEmbeddingService()

    chunk_embeddings = [
        [1, 0, 0],
        [0, 1, 0],
    ]

    semantic_search(
        chunks,
        "technology",
        service,
        chunk_embeddings,
    )

    assert service.encode_called

def test_semantic_search_removes_duplicate_text():
    class FakeEmbeddingService:
        def encode(self, text):
            return [1, 0, 0]

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Koło naukowe Apple",
        },
        {
            "chunk_id": 2,
            "page": 2,
            "text": "Koło naukowe Apple",
        },
        {
            "chunk_id": 3,
            "page": 3,
            "text": "Python programming",
        },
    ]

    chunk_embeddings = [
        [0.9, 0.1, 0],
        [0.8, 0.2, 0],
        [0, 1, 0],
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "Apple",
        service,
        chunk_embeddings,
        top_k=5,
        min_score=0.0,
    )

    texts = [result["text"] for result in results]

    assert texts.count("Koło naukowe Apple") == 1
    assert len(results) == 2

def test_semantic_search_finds_exact_text_even_with_low_semantic_score():
    class FakeEmbeddingService:
        def encode(self, text):
            if text == "Wriggers":
                return [1, 0, 0]

            return [0, 1, 0]

    chunks = [
        {
            "chunk_id": 1,
            "page": 10,
            "text": "\nWriggers",
        },
        {
            "chunk_id": 2,
            "page": 11,
            "text": "Completely unrelated text",
        },
    ]

    chunk_embeddings = [
        [0, 1, 0],
        [0, 1, 0],
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "Wriggers",
        service,
        chunk_embeddings,
        top_k=5,
        min_score=0.95,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1
    assert results[0]["text"] == "\nWriggers"


def test_semantic_search_normalizes_whitespace_for_exact_match():
    class FakeEmbeddingService:
        def encode(self, text):
            return [1, 0, 0]

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "\n\nJan\nWriggers   Berlin\n",
        },
    ]

    chunk_embeddings = [
        [0, 1, 0],
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "Jan Wriggers Berlin",
        service,
        chunk_embeddings,
        top_k=5,
        min_score=0.99,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_semantic_search_exact_match_is_case_insensitive():
    class FakeEmbeddingService:
        def encode(self, text):
            return [1, 0, 0]

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Apple Research Center",
        },
    ]

    chunk_embeddings = [
        [0, 1, 0],
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "apple research center",
        service,
        chunk_embeddings,
        top_k=5,
        min_score=0.99,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1


def test_semantic_search_keeps_semantic_matching():
    class FakeEmbeddingService:
        def encode(self, text):
            if text == "Who supervises the club?":
                return [1, 0, 0]

            return [0, 1, 0]

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "The scientific club is supervised by Wiktor Ziętara.",
        },
    ]

    chunk_embeddings = [
        [0.95, 0.05, 0],
    ]

    service = FakeEmbeddingService()

    results = semantic_search(
        chunks,
        "Who supervises the club?",
        service,
        chunk_embeddings,
        top_k=5,
        min_score=0.9,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == 1