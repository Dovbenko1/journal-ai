import ollama


class LLMService:
    def __init__(self, client=None, model="qwen3:8b"):
        self.client = client or ollama
        self.model = model

    def generate_answer(self, query: str, context: str) -> str:
        if not context.strip():
            return "Nie znaleziono odpowiednich informacji w dokumencie."

        prompt = f"""
Odpowiedz na pytanie wyłącznie na podstawie podanego kontekstu.

Jeżeli odpowiedzi nie ma w kontekście, powiedz:
"Nie znaleziono odpowiednich informacji w dokumencie."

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


from app.llm_service import LLMService


class FakeClient:
    def chat(self, model, messages):
        return {
            "message": {
                "content": "Miłosz Staszewski"
            }
        }


class FailingClient:
    def chat(self, model, messages):
        raise Exception("Ollama is unavailable")


def test_llm_service_generates_answer_from_context():
    service = LLMService(client=FakeClient())

    result = service.generate_answer(
        "Kto jest opiekunem koła naukowego Apple?",
        "Koło naukowe: Apple Opiekun koła: Miłosz Staszewski",
    )

    assert result == "Miłosz Staszewski"


def test_llm_service_handles_empty_context():
    service = LLMService(client=FakeClient())

    result = service.generate_answer(
        "Gdzie jest Apple?",
        "",
    )

    assert "Nie znaleziono" in result


def test_llm_service_handles_client_error():
    service = LLMService(client=FailingClient())

    try:
        service.generate_answer(
            "Gdzie jest Apple?",
            "Koło naukowe: Apple",
        )
        assert False
    except RuntimeError as exc:
        assert str(exc) == "LLM service is unavailable."