class DocumentStore:
    def __init__(self):
        self.chunks = []
        self.embeddings = []

    def clear(self):
        self.chunks.clear()
        self.embeddings.clear()

    def save(self, chunks, embeddings):
        self.chunks = chunks
        self.embeddings = embeddings

    def get_chunks(self):
        return self.chunks

    def get_embeddings(self):
        return self.embeddings

    def is_empty(self):
        return len(self.chunks) == 0