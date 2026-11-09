"""
Эксперимент для выбора порога min_score.

Для каждого вопроса из tests/search_queries.json считается максимальная
косинусная близость к фрагментам документа. Хороший порог — тот,
что лежит между оценками релевантных (expected=true) и нерелевантных
(expected=false) вопросов.

Запуск из корня проекта:  python -m experiments.threshold_experiment
"""

import json

from app.document_processor import extract_pages, split_text_with_page_numbers
from app.embedding_service import EmbeddingService
from app.semantic_search import cosine_similarity


PDF_PATH = "uploads/Prezentacja_techniczny_projekt_semestr_1 (1).pdf"
QUERIES_PATH = "tests/search_queries.json"


def main():
    print("Loading document...")
    chunks = split_text_with_page_numbers(extract_pages(PDF_PATH))
    print(f"Chunks loaded: {len(chunks)}")

    print("Loading embedding model...")
    embedding_service = EmbeddingService()
    chunk_embeddings = embedding_service.encode_many(
        [chunk["text"] for chunk in chunks]
    )

    with open(QUERIES_PATH, "r", encoding="utf-8") as file:
        queries = json.load(file)

    print()
    print("=" * 70)
    print("SEMANTIC SEARCH EXPERIMENT")
    print("=" * 70)

    relevant_scores = []
    irrelevant_scores = []

    for item in queries:
        query_embedding = embedding_service.encode(item["query"])

        top_score = max(
            cosine_similarity(query_embedding, embedding)
            for embedding in chunk_embeddings
        )

        if item["expected"]:
            relevant_scores.append(top_score)
        else:
            irrelevant_scores.append(top_score)

        print(
            f"{top_score:.4f}  "
            f"{'relevant  ' if item['expected'] else 'irrelevant'}  "
            f"{item['query']}"
        )

    print()
    print(f"Min score of relevant queries:   {min(relevant_scores):.4f}")
    print(f"Max score of irrelevant queries: {max(irrelevant_scores):.4f}")

    if min(relevant_scores) > max(irrelevant_scores):
        threshold = (min(relevant_scores) + max(irrelevant_scores)) / 2
        print(f"Suggested min_score (midpoint):  {threshold:.4f}")
    else:
        print("Relevant and irrelevant scores overlap: no clean threshold.")


if __name__ == "__main__":
    main()
