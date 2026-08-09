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