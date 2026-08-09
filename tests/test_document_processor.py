from app.document_processor import clean_text, split_into_chunks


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