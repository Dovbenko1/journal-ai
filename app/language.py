import re


NOT_FOUND = {
    "ru": "Не найдено в документе.",
    "pl": "Nie znaleziono w dokumencie.",
    "en": "Not found in the document.",
}

POLISH_LETTERS = re.compile(r"[ąćęłńóśźż]", re.IGNORECASE)
CYRILLIC_LETTERS = re.compile(r"[а-яё]", re.IGNORECASE)

POLISH_WORDS = {
    "kto", "co", "gdzie", "kiedy", "ile", "jak", "jaki", "jaka", "jakie",
    "czy", "dlaczego", "jest", "się", "oraz", "który", "która", "które",
}


def detect_language(text: str) -> str:
    """
    Простое определение языка вопроса: ru, pl или en.

    Достаточно для выбора фразы отказа; полноценная библиотека
    определения языка здесь не нужна.
    """

    if CYRILLIC_LETTERS.search(text):
        return "ru"

    if POLISH_LETTERS.search(text):
        return "pl"

    words = set(re.findall(r"\w+", text.casefold()))

    if words & POLISH_WORDS:
        return "pl"

    return "en"


def not_found_message(query: str) -> str:
    return NOT_FOUND[detect_language(query)]


def is_not_found(answer: str) -> bool:
    normalized = answer.strip().casefold()

    return any(
        normalized == message.casefold()
        for message in NOT_FOUND.values()
    )
