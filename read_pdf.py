import pymupdf


PDF_PATH = "uploads/Andrii Dovbenko (4).pdf"


def read_pdf(path: str):
    document = pymupdf.open(path)

    print(f"Количество страниц: {len(document)}")

    for page_number, page in enumerate(document, start=1):
        text = page.get_text()

        print(f"\n--- Страница {page_number} ---")
        print(text[:1000])

    document.close()


if __name__ == "__main__":
    read_pdf(PDF_PATH)