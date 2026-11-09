"""
Оценка ответов всей RAG-системы (поиск + reranker + LLM).

Для вопросов из experiments/eval_answers.json проверяется:
- вопросы по документу: ответ содержит ожидаемые ключевые слова
  ("any" — хотя бы одно, "all" — все);
- вопросы не по документу ("unanswerable"): система отказывается
  отвечать (found=False), причём на языке вопроса.

Требуется запущенная Ollama. Запуск из корня проекта:
    python -m experiments.evaluate_answers

Результаты сохраняются в experiments/results/answers_eval.md
"""

import json
import time
from pathlib import Path

from app.document_processor import extract_pages, split_text_with_page_numbers
from app.embedding_service import EmbeddingService
from app.evaluation import mean
from app.keyword_search import hybrid_search
from app.language import NOT_FOUND
from app.llm_service import LLMService
from app.rag_service import RAGService
from app.reranker import Reranker


QUESTIONS_PATH = Path("experiments/eval_answers.json")
UPLOADS_DIR = Path("uploads")
RESULTS_PATH = Path("experiments/results/answers_eval.md")


class InMemoryStore:
    """Хранилище в памяти: оценка не трогает рабочую базу chroma_db/."""

    def __init__(self):
        self.chunks = []
        self.embeddings = []

    def add(self, chunks, embeddings):
        self.chunks.extend(chunks)
        self.embeddings.extend(embeddings)

    def get_chunks(self, document=None):
        return [
            chunk for chunk in self.chunks
            if document is None or chunk["document"] == document
        ]

    def get_embeddings(self, document=None):
        return [
            embedding
            for chunk, embedding in zip(self.chunks, self.embeddings)
            if document is None or chunk["document"] == document
        ]


def is_correct(answer, item):
    text = answer.casefold()

    if "all" in item:
        return all(word.casefold() in text for word in item["all"])

    return any(word.casefold() in text for word in item["any"])


def main():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))

    embedding_service = EmbeddingService()
    store = InMemoryStore()

    for name in sorted({item["document"] for item in questions}):
        chunks = split_text_with_page_numbers(extract_pages(UPLOADS_DIR / name))

        for chunk in chunks:
            chunk["document"] = name

        store.add(
            chunks,
            embedding_service.encode_many([c["text"] for c in chunks]),
        )

    rag_service = RAGService(
        embedding_service=embedding_service,
        document_store=store,
        llm_service=LLMService(),
        reranker=Reranker(),
        search_function=hybrid_search,  # как в main.py
    )

    print(f"Model: {rag_service.llm_service.model}")

    # Прогрев: первая генерация включает загрузку модели в память.
    rag_service.answer_question("warmup", document=questions[0]["document"])

    rows = []

    for item in questions:
        start = time.perf_counter()
        result = rag_service.answer_question(
            item["question"],
            document=item["document"],
        )
        elapsed = time.perf_counter() - start

        answer = result["answer"]
        unanswerable = item.get("unanswerable", False)

        if unanswerable:
            correct = not result["found"]
            language_ok = answer.strip() == NOT_FOUND[item["lang"]]
        else:
            correct = result["found"] and is_correct(answer, item)
            language_ok = None

        rows.append({
            **item,
            "answer": answer,
            "found": result["found"],
            "correct": correct,
            "language_ok": language_ok,
            "time": elapsed,
            "llm_time": result["timings"]["llm"],
        })

        print(
            f"{'✅' if correct else '❌'} {elapsed:5.1f}s  "
            f"{item['question']}  ->  {answer[:100]}",
            flush=True,
        )

    write_report(rows, rag_service.llm_service.model)
    print(f"\nReport saved to {RESULTS_PATH}")


def write_report(rows, model):
    answerable = [r for r in rows if not r.get("unanswerable")]
    unanswerable = [r for r in rows if r.get("unanswerable")]

    lines = [
        "# Оценка ответов RAG-системы",
        "",
        f"Модель: `{model}`. Вопросов: {len(rows)} "
        f"({len(answerable)} по документу, {len(unanswerable)} не по документу).",
        "",
        "| метрика | значение |",
        "|---|---|",
        f"| правильные ответы на вопросы по документу | "
        f"{sum(r['correct'] for r in answerable)}/{len(answerable)} "
        f"({mean(r['correct'] for r in answerable):.0%}) |",
        f"| ложные отказы (ответ есть, но система сказала «не найдено») | "
        f"{sum(not r['found'] for r in answerable)}/{len(answerable)} |",
        f"| правильные отказы на вопросы не по документу | "
        f"{sum(r['correct'] for r in unanswerable)}/{len(unanswerable)} "
        f"({mean(r['correct'] for r in unanswerable):.0%}) |",
        f"| отказ на языке вопроса | "
        f"{sum(bool(r['language_ok']) for r in unanswerable)}/{len(unanswerable)} |",
        f"| среднее время ответа | {mean(r['time'] for r in rows):.1f} с |",
        f"| из них генерация LLM | {mean(r['llm_time'] for r in rows):.1f} с |",
        "",
        "## Ответы",
        "",
        "| | вопрос | ответ | время, с |",
        "|---|---|---|---|",
    ]

    for row in rows:
        answer = row["answer"].replace("\n", " ").replace("|", "\\|")

        if len(answer) > 160:
            answer = answer[:157] + "…"

        lines.append(
            f"| {'✅' if row['correct'] else '❌'} | {row['question']} "
            f"| {answer} | {row['time']:.1f} |"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
