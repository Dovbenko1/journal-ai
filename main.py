from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.document_processor import split_text_with_page_numbers
from app.document_store import DocumentStore
from app.embedding_service import EmbeddingService
from app.llm_service import LLMService
from app.rag_service import RAGService
from app.reranker import Reranker
from app.semantic_search import semantic_search


app = FastAPI()

embedding_service = EmbeddingService()
document_store = DocumentStore()
llm_service = LLMService()
reranker = Reranker()

rag_service = RAGService(
    embedding_service=embedding_service,
    document_store=document_store,
    llm_service=llm_service,
    reranker=reranker,
)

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

    chunks = split_text_with_page_numbers(pages)

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = embedding_service.encode_many(texts)

    document_store.save(
        chunks,
        embeddings,
    )

    return {
        "status": "uploaded",
        "filename": file.filename,
        "pages": len(pages),
        "content": pages
    }


class SearchRequest(BaseModel):
    query: str


class AskRequest(BaseModel):
    query: str


@app.post("/documents/search")
def search_documents(request: SearchRequest):
    results = semantic_search(
        document_store.get_chunks(),
        request.query,
        embedding_service,
        document_store.get_embeddings(),
        top_k=10,
        min_score=0.0,
    )

    return {
        "query": request.query,
        "results": results,
    }


@app.post("/documents/ask")
def ask_question(request: AskRequest):
    try:
        return rag_service.answer_question(
            request.query,
            top_k=5,
            candidate_k=20,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc