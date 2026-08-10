from pathlib import Path

import pymupdf

from app.document_processor import split_text_with_page_numbers
from app.embedding_service import EmbeddingService
from app.semantic_search import semantic_search


PDF_PATH = Path("uploads/Prezentacja_techniczny_projekt_semestr_1 (1).pdf")


def load_pdf_chunks():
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

    chunks = load_pdf_chunks()

    print(f"Chunks loaded: {len(chunks)}")

    print("Loading embedding model...")

    embedding_service = EmbeddingService()

    query = "loty na Marsa i życie na innych planetach"

    print(f"\nQuery: {query}")
    print("Searching...\n")

    results = semantic_search(
        chunks,
        query,
        embedding_service,
        top_k=5,
    )

    for index, result in enumerate(results, start=1):
        print(f"--- RESULT {index} ---")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Page: {result['page']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Text: {result['text']}")
        print()


if __name__ == "__main__":
    main()