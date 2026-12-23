from pathlib import Path
import unicodedata
from app.ingestion.layout_parser import extract_layout_text

import pymupdf


def clean_text(text: str) -> str:
    """Normalize extracted PDF text."""

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\u00ad", "")

    return text.strip()


def extract_pdf(pdf_path: str | Path) -> list[dict]:
    """Extract text and page-level metadata from a PDF."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    pages = []

    with pymupdf.open(pdf_path) as document:

        if document.needs_pass:
            raise ValueError("Encrypted PDF is unsupported")

        # PyMuPDF metadata is valid at runtime.
        metadata = document.metadata or {}  # pylint: disable=no-member

        for page_number, page in enumerate(
            document, start=1
        ):

            raw_text = extract_layout_text(page)
            text = clean_text(raw_text)

            page_record = {
                "paper_id": pdf_path.stem,
                "source": pdf_path.name,
                "title": metadata.get("title") or pdf_path.stem,
                "page_number": page_number,
                "text": text,
                "word_count": len(text.split()),
                "needs_ocr": not bool(text)
            }

            pages.append(page_record)

    return pages
