from app.document_store import DocumentStore


def test_store_is_empty_initially():
    store = DocumentStore()

    assert store.is_empty()


def test_store_saves_chunks_and_embeddings():
    store = DocumentStore()

    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Apple technology",
        }
    ]

    embeddings = [
        [1, 0, 0]
    ]

    store.save(chunks, embeddings)

    assert not store.is_empty()
    assert store.get_chunks() == chunks
    assert store.get_embeddings() == embeddings


def test_store_clear():
    store = DocumentStore()

    store.save(
        [{"chunk_id": 1}],
        [[1, 0, 0]],
    )

    store.clear()

    assert store.is_empty()
    assert store.get_chunks() == []
    assert store.get_embeddings() == []