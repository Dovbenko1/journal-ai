import pytest

from app.llm_service import LLMService


def test_llm_service_requires_implementation():
    service = LLMService()

    with pytest.raises(NotImplementedError):
        service.generate_answer(
            "What is Apple?",
            "Apple is a scientific club.",
        )