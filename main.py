import logging
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.document_processor import extract_pages, split_text_with_page_numbers
from app.document_store import DocumentStore
from app.embedding_service import EmbeddingService
from app.keyword_search import hybrid_search
from app.llm_service import LLMService
from app.rag_service import RAGService
from app.reranker import Reranker


# Минимальная косинусная близость фрагмента к вопросу (до reranker).
# Порог намеренно выключен: эксперимент (experiments/threshold_experiment.py) показал,
# что оценки релевантных и нерелевантных вопросов пересекаются.
# Например, "Who are the authors of the paper?" нужен фрагмент со
# score 0.115, а нерелевантный "historia Polski w XIX wieku" даёт 0.52.
# Любой порог выше ~0.1 отрезал бы правильные фрагменты ещё до reranker.
# Отказ на вопросы не по теме обеспечивает инструкция в промпте LLM.
MIN_SCORE = 0.0

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

embedding_service = EmbeddingService()
document_store = DocumentStore()
llm_service = LLMService()
reranker = Reranker()

rag_service = RAGService(
    embedding_service=embedding_service,
    document_store=document_store,
    llm_service=llm_service,
    reranker=reranker,
    # Гибридный поиск (семантика + BM25): по оценке на 34 вопросах
    # он не хуже чисто семантического ни в одной конфигурации и
    # лучше при маленьких фрагментах (experiments/evaluate_retrieval.py).
    search_function=hybrid_search,
)


@asynccontextmanager
async def lifespan(app):
    # Загружаем модели при старте сервера, а не при первом запросе,
    # чтобы первый вопрос не ждал загрузки моделей.
    embedding_service.encode("warmup")
    reranker.rerank("warmup", [{"text": "warmup"}])
    yield


app = FastAPI(title="Journal AI", lifespan=lifespan)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 МБ


STATIC_DIR = Path(__file__).parent / "static"


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def index():
    # Веб-интерфейс для работы с документами.
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "llm_model": llm_service.model}


# Обычный def (не async): извлечение текста и расчёт embeddings —
# тяжёлые синхронные операции. FastAPI выполнит такой обработчик
# в отдельном потоке и не заблокирует остальные запросы.
@app.post("/documents/upload")
def upload_document(file: UploadFile = File(...)):
    # Берём только имя файла без пути, чтобы имя вида
    # "../../x.pdf" не позволило записать файл вне uploads/.
    filename = Path(file.filename or "").name

    if not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed.",
        )

    file_path = UPLOAD_DIR / filename

    with file_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    if file_path.stat().st_size > MAX_UPLOAD_BYTES:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=413,
            detail="The file is too large (maximum 50 MB).",
        )

    try:
        pages = extract_pages(file_path)
    except Exception as exc:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=400,
            detail="The file is not a valid PDF.",
        ) from exc

    chunks = split_text_with_page_numbers(pages)

    if not chunks:
        file_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=422,
            detail=(
                "No text found in the PDF. "
                "It may be a scanned document without a text layer."
            ),
        )

    embeddings = embedding_service.encode_many(
        [chunk["text"] for chunk in chunks]
    )

    document_store.save(
        filename,
        chunks,
        embeddings,
    )

    return {
        "status": "uploaded",
        "filename": filename,
        "pages": len(pages),
        "chunks": len(chunks),
    }


@app.get("/documents")
def list_documents():
    return {"documents": document_store.list_documents()}


@app.delete("/documents/{filename}")
def delete_document(filename: str):
    filename = Path(filename).name

    if not document_store.get_chunks(filename):
        raise HTTPException(
            status_code=404,
            detail="Document not found.",
        )

    document_store.delete_document(filename)
    (UPLOAD_DIR / filename).unlink(missing_ok=True)

    return {"status": "deleted", "filename": filename}


class SearchRequest(BaseModel):
    query: str
    # None — искать по всем документам.
    document: str | None = None


class AskRequest(BaseModel):
    query: str
    # None — искать по всем документам.
    document: str | None = None


@app.post("/documents/search")
def search_documents(request: SearchRequest):
    results = hybrid_search(
        document_store.get_chunks(request.document),
        request.query,
        embedding_service,
        document_store.get_embeddings(request.document),
        top_k=10,
        min_score=MIN_SCORE,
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
            min_score=MIN_SCORE,
            document=request.document,
        )
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        ) from exc
