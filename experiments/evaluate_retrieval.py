"""
Оценка качества поиска (retrieval) для разных настроек RAG.

Сравниваются:
- размер фрагмента (chunk_size) и перекрытие (overlap);
- семантический поиск (bi-encoder) и гибридный поиск (семантика + BM25);
- каждый из них без reranker и с reranker (cross-encoder).

Для каждого вопроса из experiments/eval_questions.json известна страница
с ответом. Считаются Hit@1, Hit@3, Hit@5 и MRR@5 (см. app/evaluation.py).
LLM в оценке не участвует — проверяется только поиск контекста.

Запуск из корня проекта:
    python -m experiments.evaluate_retrieval

Результаты сохраняются в experiments/results/retrieval_eval.md
"""

import json
import time
from collections import defaultdict
from pathlib import Path

from app.document_processor import extract_pages, split_text_with_page_numbers
from app.embedding_service import EmbeddingService
from app.evaluation import hit_at_k, mean, reciprocal_rank
from app.keyword_search import hybrid_search
from app.reranker import Reranker
from app.semantic_search import semantic_search


QUESTIONS_PATH = Path("experiments/eval_questions.json")
UPLOADS_DIR = Path("uploads")
RESULTS_PATH = Path("experiments/results/retrieval_eval.md")

CHUNK_SIZES = [500, 1000, 1500]
OVERLAPS = [0, 200]

# Как в RAGService: 20 кандидатов -> reranker -> 5 лучших.
CANDIDATE_K = 20
TOP_K = 5


def evaluate(results, expected_pages):
    return {
        "hit@1": hit_at_k(results, expected_pages, 1),
        "hit@3": hit_at_k(results, expected_pages, 3),
        "hit@5": hit_at_k(results, expected_pages, 5),
        "mrr@5": reciprocal_rank(results, expected_pages, 5),
    }


def summarize(rows):
    return {
        metric: mean(row[metric] for row in rows)
        for metric in ["hit@1", "hit@3", "hit@5", "mrr@5", "time"]
    }


def main():
    questions = json.loads(QUESTIONS_PATH.read_text(encoding="utf-8"))
    documents = sorted({item["document"] for item in questions})

    print(f"Questions: {len(questions)}, documents: {len(documents)}")

    pages_by_document = {
        name: extract_pages(UPLOADS_DIR / name)
        for name in documents
    }

    embedding_service = EmbeddingService()
    reranker = Reranker()

    # Прогрев моделей, чтобы загрузка не попала в замеры времени.
    embedding_service.encode("warmup")
    reranker.rerank("warmup", [{"text": "warmup"}])

    summary_rows = []
    per_question = defaultdict(dict)

    for chunk_size in CHUNK_SIZES:
        for overlap in OVERLAPS:
            config = f"chunk={chunk_size}, overlap={overlap}"
            print(f"\n=== {config}")

            index = {}

            for name, pages in pages_by_document.items():
                chunks = split_text_with_page_numbers(
                    pages,
                    chunk_size=chunk_size,
                    overlap=overlap,
                )
                embeddings = embedding_service.encode_many(
                    [chunk["text"] for chunk in chunks]
                )
                index[name] = (chunks, embeddings)

            methods = [
                "semantic",
                "hybrid",
                "semantic + reranker",
                "hybrid + reranker",
            ]
            rows = {method: [] for method in methods}

            for item in questions:
                chunks, embeddings = index[item["document"]]
                variants = {}

                for search_name, search in [
                    ("semantic", semantic_search),
                    ("hybrid", hybrid_search),
                ]:
                    start = time.perf_counter()
                    candidates = search(
                        chunks,
                        item["question"],
                        embedding_service,
                        embeddings,
                        top_k=CANDIDATE_K,
                    )
                    search_time = time.perf_counter() - start

                    start = time.perf_counter()
                    reranked = reranker.rerank(
                        item["question"],
                        candidates,
                        top_k=TOP_K,
                    )
                    rerank_time = time.perf_counter() - start

                    variants[search_name] = (candidates[:TOP_K], search_time)
                    variants[f"{search_name} + reranker"] = (
                        reranked,
                        search_time + rerank_time,
                    )

                for method, (results, elapsed) in variants.items():
                    row = evaluate(results, item["pages"])
                    row["time"] = elapsed
                    row["lang"] = item["lang"]
                    rows[method].append(row)

                    per_question[(config, method)][item["question"]] = (
                        row["hit@1"],
                        results[0]["page"] if results else None,
                    )

            for method, method_rows in rows.items():
                summary = summarize(method_rows)
                summary.update(
                    chunk_size=chunk_size,
                    overlap=overlap,
                    method=method,
                    chunks=sum(len(c) for c, _ in index.values()),
                    by_lang={
                        lang: mean(
                            r["hit@1"] for r in method_rows if r["lang"] == lang
                        )
                        for lang in sorted({r["lang"] for r in method_rows})
                    },
                )
                summary_rows.append(summary)

                print(
                    f"{method:20} hit@1={summary['hit@1']:.2f} "
                    f"hit@3={summary['hit@3']:.2f} "
                    f"hit@5={summary['hit@5']:.2f} "
                    f"mrr@5={summary['mrr@5']:.3f} "
                    f"time={summary['time']:.2f}s"
                )

    write_report(questions, summary_rows, per_question)
    print(f"\nReport saved to {RESULTS_PATH}")


def write_report(questions, summary_rows, per_question):
    languages = sorted({item["lang"] for item in questions})
    best = max(summary_rows, key=lambda row: (row["mrr@5"], row["hit@1"]))

    lines = [
        "# Оценка качества поиска",
        "",
        f"Вопросов: {len(questions)} "
        f"({', '.join(f'{lang}: {sum(q['lang'] == lang for q in questions)}' for lang in languages)}). "
        f"Кандидатов для reranker: {CANDIDATE_K}, в контекст LLM: {TOP_K}.",
        "",
        "| chunk_size | overlap | метод | фрагментов | Hit@1 | Hit@3 | Hit@5 | MRR@5 | время, с |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    for row in summary_rows:
        lines.append(
            f"| {row['chunk_size']} | {row['overlap']} | {row['method']} "
            f"| {row['chunks']} "
            f"| {row['hit@1']:.2f} | {row['hit@3']:.2f} | {row['hit@5']:.2f} "
            f"| {row['mrr@5']:.3f} | {row['time']:.2f} |"
        )

    lines += [
        "",
        f"Лучшая конфигурация по MRR@5: chunk_size={best['chunk_size']}, "
        f"overlap={best['overlap']}, {best['method']} "
        f"(MRR@5={best['mrr@5']:.3f}, Hit@1={best['hit@1']:.2f}).",
        "",
        "## Hit@1 по языкам вопроса",
        "",
        "| chunk_size | overlap | метод | " + " | ".join(languages) + " |",
        "|---|---|---|" + "---|" * len(languages),
    ]

    for row in summary_rows:
        lines.append(
            f"| {row['chunk_size']} | {row['overlap']} | {row['method']} | "
            + " | ".join(f"{row['by_lang'].get(lang, 0):.2f}" for lang in languages)
            + " |"
        )

    config = f"chunk={best['chunk_size']}, overlap={best['overlap']}"
    methods = ["semantic", "hybrid", "semantic + reranker", "hybrid + reranker"]

    lines += [
        "",
        f"## Вопросы для лучшего размера фрагмента ({config})",
        "",
        "Страница первого результата; ✅ — правильная страница.",
        "",
        "| вопрос | ожидаемые страницы | " + " | ".join(methods) + " |",
        "|---|---|" + "---|" * len(methods),
    ]

    for item in questions:
        q = item["question"]
        cells = []

        for method in methods:
            hit, page = per_question[(config, method)][q]
            cells.append(f"{page} {'✅' if hit else '❌'}")

        lines.append(
            f"| {q} | {', '.join(map(str, item['pages']))} | "
            + " | ".join(cells)
            + " |"
        )

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
