from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

from app.document_processor import split_text_with_page_numbers
from app.embedding_service import EmbeddingService
from app.semantic_search import semantic_search


app = FastAPI()

embedding_service = EmbeddingService()

document_chunks = []
document_embeddings = []

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


@app.get("/")
def root():
    return {"message": "Journal AI is running"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        return {
            "status": "error",
            "message": "Only PDF files are allowed"
        }

    file_path = UPLOAD_DIR / file.filename

    with file_path.open("wb") as buffer:
        while chunk := await file.read(1024 * 1024):
            buffer.write(chunk)

    document = pymupdf.open(file_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text()

        pages.append({
            "page": page_number,
            "text": text
        })

    document.close()

    document_chunks.clear()

    document_chunks.extend(
        split_text_with_page_numbers(pages)
        )

    document_embeddings.clear()

    texts = [
        chunk["text"]
        for chunk in document_chunks
    ]

    document_embeddings.extend(
            embedding_service.encode_many(texts)
            )

    return {
        "status": "uploaded",
        "filename": file.filename,
        "pages": len(pages),
        "content": pages
    }


class SearchRequest(BaseModel):
    query: str


@app.post("/documents/search")
def search_documents(request: SearchRequest):
    results = semantic_search(
        document_chunks,
        request.query,
        embedding_service,
        document_embeddings,
        top_k=5,
        min_score=0.45,
)

    return {
        "query": request.query,
        "results": results,
    }