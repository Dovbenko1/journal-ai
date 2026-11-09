from app.document_processor import (
    clean_text,
    extract_pages,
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



def test_split_with_overlap_repeats_tail_of_previous_chunk():
    text = "one two three four five six seven eight nine ten"

    chunks = split_into_chunks(text, chunk_size=20, overlap=10)

    assert len(chunks) > 1

    for previous, current in zip(chunks, chunks[1:]):
        last_word = previous.split()[-1]
        assert current.split()[0] in previous.split()
        assert last_word in current.split()

    for chunk in chunks:
        assert len(chunk) <= 20


def test_split_with_overlap_keeps_all_words():
    words = [f"w{i}" for i in range(100)]

    chunks = split_into_chunks(" ".join(words), chunk_size=40, overlap=15)

    seen = []
    for chunk in chunks:
        for word in chunk.split():
            if word not in seen:
                seen.append(word)

    assert seen == words


def test_split_does_not_create_empty_chunk_for_long_word():
    chunks = split_into_chunks("x" * 50 + " short", chunk_size=10)

    assert "" not in chunks
    assert chunks == ["x" * 50, "short"]


def test_extract_pages(tmp_path):
    import pymupdf

    path = tmp_path / "sample.pdf"

    with pymupdf.open() as document:
        for text in ["First page text", "Second page text"]:
            page = document.new_page()
            page.insert_text((72, 72), text)
        document.save(path)

    pages = extract_pages(path)

    assert [page["page"] for page in pages] == [1, 2]
    assert "First page text" in pages[0]["text"]
    assert "Second page text" in pages[1]["text"]
