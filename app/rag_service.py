from app.semantic_search import semantic_search


class RAGService:
    def __init__(self, embedding_service, document_store, llm_service):
        self.embedding_service = embedding_service
        self.document_store = document_store
        self.llm_service = llm_service

    def answer_question(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = 0.45,
    ):
        chunks = self.document_store.get_chunks()
        embeddings = self.document_store.get_embeddings()

        results = semantic_search(
            chunks,
            query,
            self.embedding_service,
            embeddings,
            top_k=top_k,
            min_score=min_score,
        )

        context = "\n\n".join(
            f"[Page {result['page']}]\n{result['text']}"
            for result in results
        )

        answer = self.llm_service.generate_answer(
            query,
            context,
        )

        return {
            "query": query,
            "answer": answer,
            "sources": results,
        }