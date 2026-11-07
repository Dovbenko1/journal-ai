from app.reranker import Reranker


class FakeCrossEncoder:
    def predict(self, pairs):
        # Чем больше общих слов с вопросом, тем выше оценка.
        scores = []

        for query, text in pairs:
            query_words = set(query.casefold().split())
            text_words = set(text.casefold().split())
            scores.append(len(query_words & text_words))

        return scores


def test_reranker_sorts_by_cross_encoder_score():
    reranker = Reranker(model=FakeCrossEncoder())

    results = [
        {"chunk_id": 1, "page": 1, "text": "unrelated text", "score": 0.9},
        {"chunk_id": 2, "page": 2, "text": "who supervises the club", "score": 0.1},
    ]

    reranked = reranker.rerank("who supervises the club", results, top_k=2)

    assert [item["chunk_id"] for item in reranked] == [2, 1]
    assert reranked[0]["rerank_score"] == 4.0
    # Исходный semantic score сохраняется для анализа.
    assert reranked[0]["score"] == 0.1


def test_reranker_respects_top_k():
    reranker = Reranker(model=FakeCrossEncoder())

    results = [
        {"chunk_id": i, "page": 1, "text": f"text {i}", "score": 0.5}
        for i in range(5)
    ]

    assert len(reranker.rerank("text", results, top_k=2)) == 2


def test_reranker_handles_empty_results():
    reranker = Reranker(model=FakeCrossEncoder())

    assert reranker.rerank("anything", [], top_k=5) == []


def test_reranker_does_not_load_model_on_init():
    reranker = Reranker(model_name="does-not-exist")

    assert reranker._model is None
