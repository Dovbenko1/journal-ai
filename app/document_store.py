import chromadb


DEFAULT_PATH = "chroma_db"
COLLECTION_NAME = "chunks"


class DocumentStore:
    """
    Хранилище фрагментов документов и их embeddings на базе ChromaDB.

    Данные сохраняются на диск (папка chroma_db/), поэтому
    загруженные документы не пропадают после перезапуска сервера.
    Можно хранить несколько документов одновременно: у каждого
    фрагмента в метаданных записано имя исходного файла.
    """

    def __init__(self, path=DEFAULT_PATH, client=None):
        self.client = client or chromadb.PersistentClient(path=path)
        self.collection = self._get_collection()

        # Кэш в памяти, чтобы не читать всю коллекцию
        # из базы при каждом вопросе.
        self._cache = None

    def _get_collection(self):
        return self.client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def save(self, document, chunks, embeddings):
        """
        Сохраняет фрагменты документа.
        Если документ с таким именем уже есть, он заменяется.
        """

        self.delete_document(document)

        if not chunks:
            return

        self.collection.add(
            ids=[
                f"{document}::{chunk['chunk_id']}"
                for chunk in chunks
            ],
            embeddings=[
                [float(value) for value in embedding]
                for embedding in embeddings
            ],
            documents=[chunk["text"] for chunk in chunks],
            metadatas=[
                {
                    "document": document,
                    "chunk_id": chunk["chunk_id"],
                    "page": chunk["page"],
                }
                for chunk in chunks
            ],
        )

        self._cache = None

    def delete_document(self, document):
        self.collection.delete(where={"document": document})
        self._cache = None

    def clear(self):
        self.client.delete_collection(COLLECTION_NAME)
        self.collection = self._get_collection()
        self._cache = None

    def _load(self):
        if self._cache is not None:
            return self._cache

        data = self.collection.get(
            include=["documents", "metadatas", "embeddings"],
        )

        rows = []

        for text, metadata, embedding in zip(
            data["documents"],
            data["metadatas"],
            data["embeddings"],
        ):
            rows.append((
                {
                    "document": metadata["document"],
                    "chunk_id": metadata["chunk_id"],
                    "page": metadata["page"],
                    "text": text,
                },
                [float(value) for value in embedding],
            ))

        # ChromaDB не гарантирует порядок, поэтому сортируем:
        # документ -> порядковый номер фрагмента.
        rows.sort(
            key=lambda row: (row[0]["document"], row[0]["chunk_id"])
        )

        self._cache = rows

        return rows

    def get_chunks(self, document=None):
        return [
            chunk
            for chunk, _ in self._load()
            if document is None or chunk["document"] == document
        ]

    def get_embeddings(self, document=None):
        return [
            embedding
            for chunk, embedding in self._load()
            if document is None or chunk["document"] == document
        ]

    def list_documents(self):
        counts = {}

        for chunk, _ in self._load():
            counts[chunk["document"]] = counts.get(chunk["document"], 0) + 1

        return [
            {"document": name, "chunks": count}
            for name, count in sorted(counts.items())
        ]

    def is_empty(self):
        return len(self._load()) == 0
