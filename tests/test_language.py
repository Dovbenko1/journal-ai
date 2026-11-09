import pytest

from app.language import detect_language, is_not_found, not_found_message


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("Кто руководит научным кружком Apple?", "ru"),
        ("Kto jest opiekunem koła naukowego Apple?", "pl"),
        ("Ile semestrow trwa projekt?", "pl"),
        ("Jaki jest przepis na pizzę?", "pl"),
        ("Who are the authors of the paper?", "en"),
        ("What simulation software was used?", "en"),
    ],
)
def test_detect_language(text, language):
    assert detect_language(text) == language


def test_not_found_message_matches_question_language():
    assert not_found_message("Где проводилось исследование?") == "Не найдено в документе."
    assert not_found_message("Gdzie jest Apple?") == "Nie znaleziono w dokumencie."
    assert not_found_message("Where is Apple?") == "Not found in the document."


@pytest.mark.parametrize(
    "answer",
    [
        "Не найдено в документе.",
        "  nie znaleziono w dokumencie. ",
        "Not found in the document.",
    ],
)
def test_is_not_found(answer):
    assert is_not_found(answer)


def test_is_not_found_rejects_real_answer():
    assert not is_not_found("Miłosz Staszewski")
