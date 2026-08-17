import ollama


class LLMService:
    def __init__(self, client=None, model="qwen3:8b"):
        self.client = client or ollama
        self.model = model

    def generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "Nie znaleziono odpowiednich informacji w dokumencie."

        prompt = f"""
Odpowiadaj na pytanie wyłącznie na podstawie podanego kontekstu.

Jeżeli odpowiedzi nie ma w kontekście, napisz:
"Nie znaleziono odpowiedzi w dokumencie."

Odpowiadaj krótko i konkretnie.

Kontekst:
{context}

Pytanie:
{query}
"""

        response = self.client.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
        )

        return response["message"]["content"]