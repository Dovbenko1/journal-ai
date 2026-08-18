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
    def __init__(self):
        self.last_messages = None

    def chat(self, model, messages):
        self.last_messages = messages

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


def test_llm_service_instructs_model_not_to_invent_answers():
    fake_client = FakeClient()
    service = LLMService(client=fake_client)

    service.generate_answer(
        "Kto jest dyrektorem?",
        "[Page 1]\nKoło naukowe Apple prowadzi Miłosz Staszewski.",
    )

    prompt = fake_client.last_messages[0]["content"]

    assert "Nie wymyślaj informacji." in prompt
    assert "Nie znaleziono odpowiedzi w dokumencie." in prompt
    assert "wyłącznie na podstawie podanego kontekstu" in prompt