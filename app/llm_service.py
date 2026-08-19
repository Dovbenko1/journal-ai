import ollama


class LLMService:
    def __init__(self, client=None, model="qwen3:4b"):
        self.client = client or ollama
        self.model = model

    def generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "Nie znaleziono odpowiednich informacji w dokumencie."

        prompt = f"""
    You are a document question-answering assistant.

    Answer the user's question ONLY using the provided document context.

    Rules:
    - Use ONLY information explicitly present in the document context.
    - Do not use outside knowledge.
    - Do not invent, assume, or infer facts that are not explicitly stated.
    - First identify the exact information requested by the question.
    - Prefer exact facts and direct statements from the context.
    - Never replace a specific answer with a vague or general summary.
    - If the context contains the exact name, place, organization, date, number,
    or other fact requested by the user, use that exact information.
    - If the question asks "who", provide the person's name.
    - If the question asks "where", provide the specific location.
    - If the question asks "when", provide the date or time.
    - If the question asks "what", provide the specific thing described in the context.
    - Answer exactly what the question asks.
    - Do not add unrelated information from the context.
    - If the answer cannot be found in the context, say:
        "Nie znaleziono odpowiedzi w dokumencie."
    - Answer in the same language as the user's question.
    - Keep the answer short and concrete.

    DOCUMENT CONTEXT:
    {context}

    USER QUESTION:
    {query}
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