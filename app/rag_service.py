import re
import time

from app.semantic_search import semantic_search


def question_type(query: str) -> str:
    query = query.casefold()

    if re.search(r"\b(где|where)\b", query):
        return "where"

    if re.search(r"\b(кто|who)\b", query):
        return "who"

    if re.search(r"\b(когда|when)\b", query):
        return "when"

    if re.search(r"\b(что|какой|какая|какие|what|which)\b", query):
        return "what"

    return "general"


def rerank_results(query, results):
    qtype = question_type(query)

    if qtype == "where":
        location_terms = [
            "conducted",
            "conducted in",
            "within",
            "context",
            "industrial context",
            "industry",
            "automotive",
            "vehicle project",
            "development phase",
            "location",
            "france",
            "french",
        ]

        for result in results:
            text = result["text"].casefold()

            bonus = sum(
                0.02
                for term in location_terms
                if term in text
            )

            result["score"] += bonus

    elif qtype == "who":
        person_terms = [
            "author",
            "authors",
            "fatfouta",
            "stal-le cardinal",
            "royer",
        ]

        for result in results:
            text = result["text"].casefold()

            bonus = sum(
                0.02
                for term in person_terms
                if term in text
            )

            result["score"] += bonus

    elif qtype == "when":
        date_terms = [
            "2019",
            "date",
            "during",
            "phase",
            "august",
        ]

        for result in results:
            text = result["text"].casefold()

            bonus = sum(
                0.02
                for term in date_terms
                if term in text
            )

            result["score"] += bonus

    results.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return results


class RAGService:
    def __init__(
        self,
        embedding_service,
        document_store,
        llm_service,
    ):
        self.embedding_service = embedding_service
        self.document_store = document_store
        self.llm_service = llm_service

    def answer_question(
        self,
        query: str,
        top_k: int = 5,
        candidate_k: int = 20,
    ):
        chunks = self.document_store.get_chunks()
        embeddings = self.document_store.get_embeddings()

        search_start = time.perf_counter()

        candidates = semantic_search(
            chunks,
            query,
            self.embedding_service,
            embeddings,
            top_k=candidate_k,
            min_score=0.0,
        )

        search_time = time.perf_counter() - search_start

        candidates = rerank_results(
            query,
            candidates,
        )

        results = candidates[:top_k]

        context = "\n\n".join(
            f"[Page {result['page']}]\n{result['text']}"
            for result in results
        )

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