from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_ask_endpoint_returns_answer(monkeypatch):
    def fake_answer_question(query, top_k, min_score):
        return {
            "query": query,
            "answer": "Miłosz Staszewski",
            "sources": [],
        }

    monkeypatch.setattr(
        main.rag_service,
        "answer_question",
        fake_answer_question,
    )

    response = client.post(
        "/documents/ask",
        json={
            "query": "Kto jest opiekunem koła naukowego Apple?"
        },
    )

    assert response.status_code == 200
    assert response.json()["answer"] == "Miłosz Staszewski"


def test_ask_endpoint_returns_503_when_llm_unavailable(monkeypatch):
    def fake_answer_question(query, top_k, min_score):
        raise RuntimeError("LLM service is unavailable.")

    monkeypatch.setattr(
        main.rag_service,
        "answer_question",
        fake_answer_question,
    )

    response = client.post(
        "/documents/ask",
        json={
            "query": "Kto jest opiekunem koła naukowego Apple?"
        },
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "LLM service is unavailable."