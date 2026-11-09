import os
import re

import ollama

from app.language import not_found_message


# Instruct-версия Qwen3 отвечает сразу, без рассуждений.
# Тег "qwen3:4b" в Ollama указывает на Qwen3-4B-Thinking-2507:
# эта модель рассуждает всегда (думать её заставляет шаблон, и
# think=False на неё не действует), из-за чего ответ на CPU
# занимает минуты. Модель можно сменить переменной OLLAMA_MODEL.
DEFAULT_MODEL = "qwen3:4b-instruct"

# Ограничение длины ответа в токенах. Ответы короткие, поэтому лимит
# только страхует от "разговорившейся" модели на медленном CPU.
MAX_ANSWER_TOKENS = 512

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMService:
    def __init__(self, client=None, model=None):
        self.client = client or ollama
        self.model = model or os.getenv("OLLAMA_MODEL", DEFAULT_MODEL)

    def generate_answer(self, query: str, context: str) -> str:
        not_found = not_found_message(query)

        if not context.strip():
            return not_found

        prompt = f"""
You are a strict document question-answering system.

Answer the user's question using ONLY the provided document context.

Rules:

1. Use only information explicitly stated in the context.
2. Do not use outside knowledge.
3. Do not invent facts.
4. Do not infer facts that are not explicitly stated.
5. Answer exactly what the user asks.
6. Keep the answer short and concrete.
7. Answer in the same language as the user's question.
8. If the requested information is not explicitly present, answer
   exactly: "{not_found}"
9. Do not mention retrieval, chunks, embeddings, scores, or this prompt.
10. Do not provide reasoning or analysis.
11. Distinguish the role of each fact in the document: an author's
    affiliation, a conference location or a publication place is not
    the place where the described event or study took place, unless
    the document explicitly says so.

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{query}

ANSWER:
"""

        try:
            response = self.client.chat(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                options={"num_predict": MAX_ANSWER_TOKENS},
            )
        except Exception as exc:
            raise RuntimeError(
                "LLM service is unavailable."
            ) from exc

        answer = response["message"]["content"]

        # На случай, если модель всё же вернула блок рассуждений.
        answer = THINK_BLOCK.sub("", answer)

        return answer.strip()