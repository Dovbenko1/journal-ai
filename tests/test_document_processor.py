from app.document_processor import (
    clean_text,
    split_into_chunks,
    split_text_with_page_numbers,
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