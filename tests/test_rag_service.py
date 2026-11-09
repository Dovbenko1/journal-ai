from app.llm_service import LLMService
from app.rag_service import RAGService


class FakeEmbeddingService:
    def encode(self, text):
        if text == "technology":
            return [1, 0, 0]

        return [0, 1, 0]


class FakeLLMService:
    def __init__(self):
        self.query = None
        self.context = None

    def generate_answer(self, query, context):
        self.query = query
        self.context = context

        return "Test answer"


class FakeDocumentStore:
    def get_chunks(self, document=None):
        return [
            {
                "chunk_id": 1,
                "page": 1,
                "text": "Apple is a technology club.",
            },
            {
                "chunk_id": 2,
                "page": 2,
                "text": "Some unrelated information.",
            },
        ]

    def get_embeddings(self, document=None):
        return [
            [1, 0, 0],
            [0, 1, 0],
        ]


def test_rag_service_generates_answer_from_search_results():
    llm_service = FakeLLMService()

    rag_service = RAGService(
        embedding_service=FakeEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=llm_service,
    )

    result = rag_service.answer_question(
        "technology",
        top_k=1,
        min_score=0.5,
    )

    assert result["query"] == "technology"
    assert result["answer"] == "Test answer"

    assert len(result["sources"]) == 1
    assert result["sources"][0]["chunk_id"] == 1

    assert llm_service.query == "technology"
    assert "Apple is a technology club." in llm_service.context

def test_rag_service_includes_page_numbers_in_context():
    llm_service = FakeLLMService()

    rag_service = RAGService(
        embedding_service=FakeEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=llm_service,
    )

    rag_service.answer_question(
        "technology",
        top_k=1,
        min_score=0.5,
    )

    assert "[Page 1]" in llm_service.context
    assert "Apple is a technology club." in llm_service.context


class NoMatchEmbeddingService:
    def encode(self, text):
        return [0, 0, 1]


def test_rag_service_handles_no_search_results():
    llm_service = FakeLLMService()

    rag_service = RAGService(
        embedding_service=NoMatchEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=llm_service,
    )

    result = rag_service.answer_question(
        "completely unrelated question",
        top_k=5,
        min_score=0.5,
    )

    assert result["sources"] == []
    assert llm_service.context == ""

class FakeReranker:
    """Ставит наверх фрагмент про клуб, независимо от семантического score."""

    def __init__(self):
        self.called_with = None

    def rerank(self, query, results, top_k=5):
        self.called_with = (query, list(results), top_k)

        reranked = sorted(
            results,
            key=lambda item: "club" not in item["text"],
        )

        return reranked[:top_k]


class UnrelatedFirstEmbeddingService:
    def encode(self, text):
        # Семантически ближе второй (нерелевантный) фрагмент.
        return [0, 1, 0]


def test_rag_service_uses_reranker_order():
    llm_service = FakeLLMService()
    reranker = FakeReranker()

    rag_service = RAGService(
        embedding_service=UnrelatedFirstEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=llm_service,
        reranker=reranker,
    )

    result = rag_service.answer_question(
        "What is Apple?",
        top_k=1,
        candidate_k=2,
    )

    query, candidates, top_k = reranker.called_with

    assert query == "What is Apple?"
    assert len(candidates) == 2
    assert top_k == 1
    assert result["sources"][0]["chunk_id"] == 1
    assert "Apple is a technology club." in llm_service.context


def test_rag_service_without_reranker_keeps_semantic_order():
    llm_service = FakeLLMService()

    rag_service = RAGService(
        embedding_service=UnrelatedFirstEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=llm_service,
    )

    result = rag_service.answer_question(
        "What is Apple?",
        top_k=1,
        candidate_k=2,
    )

    assert result["sources"][0]["chunk_id"] == 2


def test_rag_service_reports_found_flag_and_timings():
    rag_service = RAGService(
        embedding_service=FakeEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=FakeLLMService(),
    )

    result = rag_service.answer_question("technology", top_k=1)

    assert result["found"] is True
    assert set(result["timings"]) == {"search", "rerank", "llm", "total"}


def test_rag_service_marks_not_found_answer():
    rag_service = RAGService(
        embedding_service=NoMatchEmbeddingService(),
        document_store=FakeDocumentStore(),
        # Настоящий LLMService: при пустом контексте модель не вызывается.
        llm_service=LLMService(client=object()),
    )

    result = rag_service.answer_question(
        "completely unrelated question",
        top_k=5,
        min_score=0.5,
    )

    assert result["answer"] == "Not found in the document."
    assert result["found"] is False


def test_rag_service_uses_custom_search_function():
    calls = []

    def fake_search(chunks, query, embedding_service, embeddings, top_k, min_score):
        calls.append((query, top_k))
        return [{"document": None, "chunk_id": 9, "page": 4, "text": "From custom search", "score": 1.0}]

    llm_service = FakeLLMService()

    rag_service = RAGService(
        embedding_service=FakeEmbeddingService(),
        document_store=FakeDocumentStore(),
        llm_service=llm_service,
        search_function=fake_search,
    )

    result = rag_service.answer_question("query", top_k=1, candidate_k=7)

    assert calls == [("query", 7)]
    assert result["sources"][0]["chunk_id"] == 9
    assert "From custom search" in llm_service.context
