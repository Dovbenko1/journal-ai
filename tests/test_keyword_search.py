from app.keyword_search import (
    BM25,
    hybrid_search,
    keyword_search,
    reciprocal_rank_fusion,
    tokenize,
)


CHUNKS = [
    {"chunk_id": 1, "page": 1, "text": "The project respects QCTW constraints."},
    {"chunk_id": 2, "page": 2, "text": "Quality and cost of the vehicle project."},
    {"chunk_id": 3, "page": 3, "text": "Completely unrelated text about cooking."},
]


def test_tokenize_lowercases_and_splits_unicode_words():
    assert tokenize("Kto jest opiekunem koła?") == ["kto", "jest", "opiekunem", "koła"]


def test_bm25_prefers_rare_exact_term():
    scores = BM25([chunk["text"] for chunk in CHUNKS]).scores("QCTW")

    assert scores[0] > 0
    assert scores[1] == 0
    assert scores[2] == 0


def test_bm25_rare_term_outweighs_common_term():
    texts = [
        "project project project",
        "project QCTW",
        "project",
    ]

    scores = BM25(texts).scores("project QCTW")

    assert scores.index(max(scores)) == 1


def test_keyword_search_skips_chunks_without_matches():
    results = keyword_search(CHUNKS, "QCTW", top_k=5)

    assert [r["chunk_id"] for r in results] == [1]
    assert results[0]["bm25_score"] > 0


def test_keyword_search_handles_empty_input():
    assert keyword_search([], "anything") == []


def test_reciprocal_rank_fusion_rewards_agreement():
    a = {"page": 1, "text": "A", "score": 0.9}
    b = {"page": 2, "text": "B", "score": 0.8}
    c = {"page": 3, "text": "C", "bm25_score": 5.0}

    fused = reciprocal_rank_fusion([
        [a, b],
        [c, {"page": 2, "text": "B", "bm25_score": 3.0}],
    ])

    # B есть в обоих списках, поэтому он выше, чем A и C.
    assert fused[0]["text"] == "B"
    assert fused[0]["score"] == 0.8
    assert fused[0]["bm25_score"] == 3.0
    assert {item["text"] for item in fused} == {"A", "B", "C"}


class OrthogonalEmbeddingService:
    """Семантика «не видит» QCTW: вопрос ближе всего ко 2-му фрагменту."""

    def encode(self, text):
        return [0, 1, 0]


def test_hybrid_search_finds_term_missed_by_semantic_search():
    embeddings = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ]

    results = hybrid_search(
        CHUNKS,
        "What does QCTW stand for?",
        OrthogonalEmbeddingService(),
        embeddings,
        top_k=2,
    )

    assert {r["chunk_id"] for r in results} == {1, 2}
