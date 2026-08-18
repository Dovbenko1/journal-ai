import time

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

        # Measure semantic search time
        search_start = time.perf_counter()

        results = semantic_search(
            chunks,
            query,
            self.embedding_service,
            embeddings,
            top_k=top_k,
            min_score=min_score,
        )

        search_time = time.perf_counter() - search_start

        # Build context for LLM
        context = "\n\n".join(
            f"[Page {result['page']}]\n{result['text']}"
            for result in results
        )

        # Measure LLM time
        llm_start = time.perf_counter()

        answer = self.llm_service.generate_answer(
            query,
            context,
        )

        llm_time = time.perf_counter() - llm_start

        total_time = search_time + llm_time

        print(
            f"RAG timing: "
            f"search={search_time:.2f}s, "
            f"llm={llm_time:.2f}s, "
            f"total={total_time:.2f}s"
        )

        return {
            "query": query,
            "answer": answer,
            "sources": results,
        }