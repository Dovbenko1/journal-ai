import json

from app.document_processor import split_text_with_page_numbers
from app.embedding_service import EmbeddingService
from app.semantic_search import semantic_search


PDF_PATH = "uploads/Prezentacja_techniczny_projekt_semestr_1 (1).pdf"


def load_document():
    import pymupdf

    document = pymupdf.open(PDF_PATH)

    pages = []

    for page_number, page in enumerate(document, start=1):
        pages.append({
            "page": page_number,
            "text": page.get_text(),
        })

    document.close()

    return split_text_with_page_numbers(pages)


def main():
    print("Loading document...")

    chunks = load_document()

    print(f"Chunks loaded: {len(chunks)}")

    print("Loading embedding model...")

    embedding_service = EmbeddingService()

    with open("tests/search_queries.json", "r", encoding="utf-8") as file:
        queries = json.load(file)

    print()
    print("=" * 70)
    print("SEMANTIC SEARCH EXPERIMENT")
    print("=" * 70)

    for item in queries:
        query = item["query"]
        expected = item["expected"]

        results = semantic_search(
            chunks,
            query,
            embedding_service,
            top_k=1,
            min_score=0.0,
        )

        if results:
            top_score = results[0]["score"]
        else:
            top_score = 0.0

        print()
        print(f"Query: {query}")
        print(f"Expected relevant: {expected}")
        print(f"Top score: {top_score:.4f}")


if __name__ == "__main__":
    main()