import pytest

from app.document_store import DocumentStore


@pytest.fixture
def store(tmp_path):
    return DocumentStore(path=str(tmp_path / "chroma"))


def make_chunks(*texts):
    return [
        {"chunk_id": index, "page": index, "text": text}
        for index, text in enumerate(texts, start=1)
    ]


def test_store_is_empty_initially(store):
    assert store.is_empty()
    assert store.get_chunks() == []
    assert store.get_embeddings() == []


def test_store_saves_chunks_and_embeddings(store):
    store.save(
        "a.pdf",
        make_chunks("Apple technology"),
        [[1.0, 0.0, 0.0]],
    )

    assert not store.is_empty()
    assert store.get_chunks() == [
        {
            "document": "a.pdf",
            "chunk_id": 1,
            "page": 1,
            "text": "Apple technology",
        }
    ]
    assert store.get_embeddings() == [[1.0, 0.0, 0.0]]


def test_store_keeps_several_documents(store):
    store.save("a.pdf", make_chunks("A1", "A2"), [[1, 0], [0, 1]])
    store.save("b.pdf", make_chunks("B1"), [[1, 1]])

    assert store.list_documents() == [
        {"document": "a.pdf", "chunks": 2},
        {"document": "b.pdf", "chunks": 1},
    ]
    assert [c["text"] for c in store.get_chunks()] == ["A1", "A2", "B1"]
    assert [c["text"] for c in store.get_chunks("b.pdf")] == ["B1"]
    # ChromaDB хранит векторы во float32, поэтому сравнение приблизительное.
    assert store.get_embeddings("b.pdf")[0] == pytest.approx([1.0, 1.0], abs=1e-6)


def test_store_replaces_document_with_same_name(store):
    store.save("a.pdf", make_chunks("old 1", "old 2"), [[1, 0], [0, 1]])
    store.save("a.pdf", make_chunks("new"), [[1, 1]])

    assert [c["text"] for c in store.get_chunks()] == ["new"]


def test_store_deletes_document(store):
    store.save("a.pdf", make_chunks("A"), [[1, 0]])
    store.save("b.pdf", make_chunks("B"), [[0, 1]])

    store.delete_document("a.pdf")

    assert [c["document"] for c in store.get_chunks()] == ["b.pdf"]


def test_store_persists_between_instances(tmp_path):
    path = str(tmp_path / "chroma")

    DocumentStore(path=path).save("a.pdf", make_chunks("A"), [[1, 0]])

    reopened = DocumentStore(path=path)

    assert [c["text"] for c in reopened.get_chunks()] == ["A"]


def test_store_clear(store):
    store.save("a.pdf", make_chunks("A"), [[1, 0]])

    store.clear()

    assert store.is_empty()
    assert store.list_documents() == []
