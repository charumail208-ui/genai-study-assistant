
from pypdf import PdfReader
from pathlib import Path


def extract_text_from_pdf(file_path):
    """
    Extract text from all pages of a PDF file.
    """

    try:
        reader = PdfReader(file_path)

        extracted_text = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text()

            if text:
                extracted_text.append(
                    f"\n--- Page {page_number} ---\n{text}"
                )

        full_text = "\n".join(extracted_text)

        if not full_text.strip():
            raise ValueError(
                "No readable text found in this PDF."
            )

        return full_text

    except Exception as e:
        raise Exception(
            f"PDF extraction failed: {e}"
        )


def extract_text_from_txt(file_path):
    """
    Extract text from a TXT file.
    """

    try:
        return Path(file_path).read_text(encoding="utf-8")

    except Exception as e:
        raise Exception(
            f"TXT extraction failed: {e}"
        )
