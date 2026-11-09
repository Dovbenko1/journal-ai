import logging
import time

from app.language import is_not_found
from app.semantic_search import semantic_search


logger = logging.getLogger(__name__)


def format_source(result):
    header = f"[Page {result['page']}]"

    if result.get("document"):
        header = f"[Document: {result['document']}] {header}"

    return f"{header}\n{result['text']}"


class RAGService:
    def __init__(
        self,
        embedding_service,
        document_store,
        llm_service,
        reranker=None,
        search_function=semantic_search,
    ):
        self.embedding_service = embedding_service
        self.document_store = document_store
        self.llm_service = llm_service
        self.reranker = reranker
        # semantic_search или hybrid_search (семантика + BM25).
        self.search_function = search_function

    def answer_question(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
        min_score: float = 0.0,
        document: str | None = None,
    ):
        # document=None — поиск по всем загруженным документам.
        chunks = self.document_store.get_chunks(document)
        embeddings = self.document_store.get_embeddings(document)

        # Этап 1: быстрый отбор кандидатов
        # (embeddings, при гибридном поиске ещё и BM25).
        search_start = time.perf_counter()

        candidates = self.search_function(
            chunks,
            query,
            self.embedding_service,
            embeddings,
            top_k=candidate_k,
            min_score=min_score,
        )

        search_time = time.perf_counter() - search_start

        # Этап 2: точное переранжирование кандидатов (cross-encoder).
        rerank_start = time.perf_counter()

        if self.reranker is not None:
            results = self.reranker.rerank(
                query,
                candidates,
                top_k=top_k,
            )
        else:
            results = candidates[:top_k]

        rerank_time = time.perf_counter() - rerank_start

        context = "\n\n".join(
            format_source(result)
            for result in results
        )

        # Этап 3: генерация ответа локальной LLM.
        llm_start = time.perf_counter()

        answer = self.llm_service.generate_answer(
            query,
            context,
        )

        llm_time = time.perf_counter() - llm_start

        total_time = search_time + rerank_time + llm_time

        logger.info(
            "RAG timing: search=%.2fs, rerank=%.2fs, llm=%.2fs, total=%.2fs",
            search_time,
            rerank_time,
            llm_time,
            total_time,
        )

        return {
            "query": query,
            "answer": answer,
            # False, если система ответила "не найдено в документе".
            "found": not is_not_found(answer),
            "sources": results,
            "timings": {
                "search": round(search_time, 3),
                "rerank": round(rerank_time, 3),
                "llm": round(llm_time, 3),
                "total": round(total_time, 3),
            },
        }
