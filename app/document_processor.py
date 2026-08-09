def clean_text(text: str) -> str:
    """
    Очищает извлечённый из PDF текст
    от лишних пробелов и пустых строк.
    """

    lines = text.splitlines()

    cleaned_lines = []

    for line in lines:
        line = line.strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def split_into_chunks(text: str, chunk_size: int = 1000) -> list[str]:
    """
    Разбивает текст на фрагменты примерно заданного размера.

    chunk_size — максимальное количество символов
    в одном фрагменте.
    """

    words = text.split()

    chunks = []
    current_chunk = []
    current_length = 0

    for word in words:
        word_length = len(word)

        if current_length + word_length + 1 > chunk_size:
            chunks.append(" ".join(current_chunk))
            current_chunk = []
            current_length = 0

        current_chunk.append(word)
        current_length += word_length + 1

    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks



def split_text_with_page_numbers(
    pages: list[dict],
    chunk_size: int = 1000
) -> list[dict]:
    """
    Разбивает страницы документа на chunks,
    сохраняя номер исходной страницы.
    """

    chunks = []
    chunk_id = 1

    for page in pages:
        page_number = page["page"]
        text = clean_text(page["text"])

        page_chunks = split_into_chunks(
            text,
            chunk_size=chunk_size
        )

        for chunk_text in page_chunks:
            chunks.append({
                "chunk_id": chunk_id,
                "page": page_number,
                "text": chunk_text
            })

            chunk_id += 1

    return chunks


def search_chunks(
    chunks: list[dict],
    query: str
) -> list[dict]:
    """
    Ищет chunks, содержащие поисковый запрос.

    Поиск выполняется без учёта регистра.
    """

    query = query.strip().lower()

    if not query:
        return []

    results = []

    for chunk in chunks:
        text = chunk["text"].lower()

        if query in text:
            results.append(chunk)

    return results