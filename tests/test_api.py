from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_ask_endpoint_returns_answer(monkeypatch):
    def fake_answer_question(query, **kwargs):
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
    def fake_answer_question(query, **kwargs):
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

# ---------- Загрузка и управление документами ----------

import pymupdf
import pytest

from app.document_store import DocumentStore


class FakeEmbeddingService:
    def encode(self, text):
        return [1.0, 0.0, 0.0]

    def encode_many(self, texts):
        return [self.encode(text) for text in texts]


@pytest.fixture
def isolated_app(tmp_path, monkeypatch):
    """Подменяет хранилище, папку загрузок и embeddings на временные."""

    store = DocumentStore(path=str(tmp_path / "chroma"))
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()

    monkeypatch.setattr(main, "document_store", store)
    monkeypatch.setattr(main, "embedding_service", FakeEmbeddingService())
    monkeypatch.setattr(main, "UPLOAD_DIR", upload_dir)

    return store, upload_dir


def make_pdf(*page_texts):
    with pymupdf.open() as document:
        for text in page_texts:
            page = document.new_page()
            if text:
                page.insert_text((72, 72), text)
        return document.tobytes()


def upload(filename, content):
    return client.post(
        "/documents/upload",
        files={"file": (filename, content, "application/pdf")},
    )


def test_upload_stores_document(isolated_app):
    store, upload_dir = isolated_app

    response = upload("report.pdf", make_pdf("First page", "Second page"))

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "report.pdf"
    assert body["pages"] == 2
    assert body["chunks"] == 2
    # Полный текст страниц в ответ больше не возвращается.
    assert "content" not in body

    assert (upload_dir / "report.pdf").exists()
    assert store.list_documents() == [{"document": "report.pdf", "chunks": 2}]


def test_upload_rejects_non_pdf(isolated_app):
    response = upload("notes.txt", b"hello")

    assert response.status_code == 400


def test_upload_rejects_broken_pdf(isolated_app):
    _, upload_dir = isolated_app

    response = upload("broken.pdf", b"not really a pdf")

    assert response.status_code == 400
    assert not (upload_dir / "broken.pdf").exists()


def test_upload_rejects_pdf_without_text(isolated_app):
    store, upload_dir = isolated_app

    response = upload("scan.pdf", make_pdf(""))

    assert response.status_code == 422
    assert store.is_empty()
    assert not (upload_dir / "scan.pdf").exists()


def test_upload_strips_path_from_filename(isolated_app, tmp_path):
    _, upload_dir = isolated_app

    response = upload("../../evil.pdf", make_pdf("Text"))

    assert response.status_code == 200
    assert response.json()["filename"] == "evil.pdf"
    assert (upload_dir / "evil.pdf").exists()
    assert not (tmp_path.parent / "evil.pdf").exists()


def test_list_and_delete_documents(isolated_app):
    store, upload_dir = isolated_app

    upload("a.pdf", make_pdf("Alpha"))
    upload("b.pdf", make_pdf("Beta"))

    documents = client.get("/documents").json()["documents"]
    assert [d["document"] for d in documents] == ["a.pdf", "b.pdf"]

    response = client.delete("/documents/a.pdf")

    assert response.status_code == 200
    assert [d["document"] for d in store.list_documents()] == ["b.pdf"]
    assert not (upload_dir / "a.pdf").exists()


def test_delete_unknown_document_returns_404(isolated_app):
    assert client.delete("/documents/missing.pdf").status_code == 404


def test_ask_passes_document_filter(monkeypatch):
    received = {}

    def fake_answer_question(query, **kwargs):
        received.update(kwargs)
        return {"query": query, "answer": "ok", "sources": []}

    monkeypatch.setattr(main.rag_service, "answer_question", fake_answer_question)

    client.post("/documents/ask", json={"query": "Q?", "document": "a.pdf"})

    assert received["document"] == "a.pdf"


def test_index_serves_web_interface():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Journal AI" in response.text


def test_health_reports_model():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["llm_model"]


def test_upload_rejects_too_large_file(isolated_app, monkeypatch):
    _, upload_dir = isolated_app
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)

    response = upload("big.pdf", make_pdf("Some text") + b"0" * 200)

    assert response.status_code == 413
    assert not (upload_dir / "big.pdf").exists()
