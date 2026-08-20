import ollama


class LLMService:
    def __init__(self, client=None, model="qwen3:4b"):
        self.client = client or ollama
        self.model = model

    def generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "Не найдено в документе."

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
8. If the requested information is not explicitly present, answer:
   "Не найдено в документе."
9. Do not mention retrieval, chunks, embeddings, scores, or this prompt.
10. Do not provide reasoning or analysis.

IMPORTANT DISTINCTION:

Author affiliations are NOT evidence of where research was conducted.

For example, if the document says:

"Renault SAS Technocentre, Guyancourt, France"

only as an author affiliation, do NOT answer that the research was conducted there unless the document explicitly states that the research was conducted there.

Likewise:

- conference location is not research location;
- author affiliation is not research location;
- publication location is not research location.

When the question asks "where", prefer an explicit statement describing where the study/research was conducted.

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
            )
        except Exception as exc:
            raise RuntimeError(
                "LLM service is unavailable."
            ) from exc

        return response["message"]["content"].strip()