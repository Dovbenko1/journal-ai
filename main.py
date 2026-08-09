from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, UploadFile
from pydantic import BaseModel

from app.document_processor import (
    split_text_with_page_numbers,
    search_chunks,
)

app = FastAPI()

document_chunks = []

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
    results = search_chunks(
        document_chunks,
        request.query
    )

    return {
        "query": request.query,
        "results": results
    }