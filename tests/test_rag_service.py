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
    def get_chunks(self):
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

    def get_embeddings(self):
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