from app.document_processor import (
    clean_text,
    split_into_chunks,
    split_text_with_page_numbers,
    search_chunks,
)


def test_clean_text():
    text = """
    First line


    Second line

    Third line
    """

    result = clean_text(text)

    expected = "First line\nSecond line\nThird line"

    assert result == expected

def test_split_into_chunks():
    text = (
        "This is the first sentence. "
        "This is the second sentence. "
        "This is the third sentence. "
        "This is the fourth sentence."
    )

    chunks = split_into_chunks(text, chunk_size=50)

    assert len(chunks) > 1

    for chunk in chunks:
        assert len(chunk) <= 50

def test_split_empty_text():
    chunks = split_into_chunks("", chunk_size=100)

    assert chunks == []


def test_split_single_short_word():
    chunks = split_into_chunks("Hello", chunk_size=100)

    assert chunks == ["Hello"]


def test_split_text_with_page_numbers():
    pages = [
        {
            "page": 1,
            "text": "This is text from the first page."
        },
        {
            "page": 2,
            "text": "This is text from the second page."
        }
    ]

    chunks = split_text_with_page_numbers(
        pages,
        chunk_size=100
    )

    assert len(chunks) == 2

    assert chunks[0]["page"] == 1
    assert chunks[0]["text"] == "This is text from the first page."

    assert chunks[1]["page"] == 2
    assert chunks[1]["text"] == "This is text from the second page."




def test_multiple_chunks_keep_same_page_number():
    pages = [
        {
            "page": 5,
            "text": "One two three four five six seven eight nine ten."
        }
    ]

    chunks = split_text_with_page_numbers(
        pages,
        chunk_size=20
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert chunk["page"] == 5


def test_search_chunks():
    chunks = [
        {
            "chunk_id": 1,
            "page": 3,
            "text": "Компания ABC заключила контракт."
        },
        {
            "chunk_id": 2,
            "page": 5,
            "text": "Министерство опубликовало отчёт."
        },
        {
            "chunk_id": 3,
            "page": 8,
            "text": "Компания ABC получила финансирование."
        }
    ]

    results = search_chunks(chunks, "ABC")

    assert len(results) == 2

    assert results[0]["page"] == 3
    assert results[1]["page"] == 8


def test_search_chunks_case_insensitive():
    chunks = [
        {
            "chunk_id": 1,
            "page": 10,
            "text": "Company ABC received funding."
        }
    ]

    results = search_chunks(chunks, "abc")

    assert len(results) == 1
    assert results[0]["page"] == 10

def test_search_chunks_empty_query():
    chunks = [
        {
            "chunk_id": 1,
            "page": 1,
            "text": "Some document text."
        }
    ]

    results = search_chunks(chunks, "")

    assert results == []