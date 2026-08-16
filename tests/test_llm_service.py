from app.llm_service import LLMService


def test_llm_service_generates_answer_from_context():
    service = LLMService()

    result = service.generate_answer(
        "Gdzie jest koło naukowe Apple?",
        "Koło naukowe: Apple Opiekun koła: Miłosz Staszewski",
    )

    assert "Apple" in result
    assert "koło naukowe" in result

def test_llm_service_handles_empty_context():
    service = LLMService()

    result = service.generate_answer(
        "Gdzie jest Apple?",
        "",
    )

    assert "Nie znaleziono" in result