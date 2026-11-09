from app.llm_service import LLMService


class FakeClient:
    def __init__(self):
        self.last_messages = None

    def chat(self, model, messages, **kwargs):
        self.last_messages = messages
        self.last_kwargs = kwargs

        return {
            "message": {
                "content": "Miłosz Staszewski"
            }
        }


class FailingClient:
    def chat(self, model, messages, **kwargs):
        raise Exception("Ollama is unavailable")


def test_llm_service_generates_answer_from_context():
    service = LLMService(client=FakeClient())

    result = service.generate_answer(
        "Kto jest opiekunem koła naukowego Apple?",
        "Koło naukowe: Apple Opiekun koła: Miłosz Staszewski",
    )

    assert result == "Miłosz Staszewski"


def test_llm_service_handles_empty_context():
    fake_client = FakeClient()
    service = LLMService(client=fake_client)

    result = service.generate_answer(
        "Gdzie jest Apple?",
        "",
    )

    assert result == "Nie znaleziono w dokumencie."
    # При пустом контексте модель вообще не вызывается.
    assert fake_client.last_messages is None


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

    assert "ONLY the provided document context" in prompt
    assert "Do not invent facts." in prompt
    assert "Nie znaleziono w dokumencie." in prompt
    assert "Koło naukowe Apple prowadzi Miłosz Staszewski." in prompt
    assert "Kto jest dyrektorem?" in prompt


def test_llm_service_prompt_is_not_tied_to_a_specific_document():
    fake_client = FakeClient()
    service = LLMService(client=fake_client)

    service.generate_answer(
        "Where was the study conducted?",
        "[Page 1]\nSome context.",
    )

    prompt = fake_client.last_messages[0]["content"]

    assert "Renault" not in prompt


def test_llm_service_limits_answer_length():
    fake_client = FakeClient()
    service = LLMService(client=fake_client)

    service.generate_answer("Pytanie?", "[Page 1]\nKontekst.")

    assert fake_client.last_kwargs["options"]["num_predict"] == 512


def test_llm_service_uses_instruct_model_by_default(monkeypatch):
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)

    assert LLMService(client=FakeClient()).model == "qwen3:4b-instruct"


def test_llm_service_model_can_be_set_by_env(monkeypatch):
    monkeypatch.setenv("OLLAMA_MODEL", "qwen3:8b")

    assert LLMService(client=FakeClient()).model == "qwen3:8b"


def test_llm_service_strips_think_block():
    class ThinkingClient:
        def chat(self, model, messages, **kwargs):
            return {
                "message": {
                    "content": "<think>\nlong reasoning\n</think>\n\nOdpowiedź"
                }
            }

    service = LLMService(client=ThinkingClient())

    assert service.generate_answer("Pytanie?", "Kontekst.") == "Odpowiedź"
