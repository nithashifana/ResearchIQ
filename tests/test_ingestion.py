from pathlib import Path

import pymupdf
import pytest

from app.ingestion.pdf_parser import extract_pdf
from app.ingestion.pdf_parser import clean_text
from app.ingestion.chunker import chunk_pages
from app.ingestion.visual_extractor import render_pdf_pages


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary PDF for testing."""

    pdf_path = tmp_path / "test_paper.pdf"

    with pymupdf.open() as document:
        page = document.new_page()

        page.insert_text(
            (72, 72),
            "ResearchIQ is a multimodal RAG system."
        )

        document.save(pdf_path)

    return pdf_path


def test_pdf_extraction(sample_pdf):

    pages = extract_pdf(sample_pdf)

    assert len(pages) == 1
    assert pages[0]["paper_id"] == "test_paper"
    assert pages[0]["page_number"] == 1
    assert "ResearchIQ" in pages[0]["text"]


def test_text_normalization():

    text = "ﬁne-tuning and eﬃcient retrieval"

    result = clean_text(text)

    assert result == "fine-tuning and efficient retrieval"


def test_missing_pdf(tmp_path):

    with pytest.raises(FileNotFoundError):
        extract_pdf(tmp_path / "missing.pdf")


def test_chunking():

    pages = [{
        "paper_id": "test",
        "source": "test.pdf",
        "page_number": 1,
        "text": " ".join(
            f"word{i}" for i in range(300)
        )
    }]

    chunks = chunk_pages(
        pages,
        chunk_size=150,
        overlap=30
    )

    assert len(chunks) == 3

    assert all(
        chunk["word_count"] <= 150
        for chunk in chunks
    )


def test_chunk_overlap():

    pages = [{
        "paper_id": "test",
        "source": "test.pdf",
        "page_number": 1,
        "text": " ".join(
            f"word{i}" for i in range(300)
        )
    }]

    chunks = chunk_pages(pages)

    for first, second in zip(chunks, chunks[1:]):

        assert first["text"].split()[-30:] == (
            second["text"].split()[:30]
        )


def test_invalid_chunk_size():

    with pytest.raises(ValueError):
        chunk_pages([], chunk_size=0)


def test_invalid_overlap():

    with pytest.raises(ValueError):
        chunk_pages(
            [],
            chunk_size=150,
            overlap=150
        )


def test_empty_page():

    pages = [{
        "paper_id": "test",
        "source": "test.pdf",
        "page_number": 1,
        "text": ""
    }]

    assert chunk_pages(pages) == []


def test_visual_rendering(sample_pdf, tmp_path):

    visuals = render_pdf_pages(
        sample_pdf,
        output_dir=tmp_path / "visuals"
    )

    assert len(visuals) == 1
    assert visuals[0]["page_number"] == 1
    assert visuals[0]["width"] > 0
    assert visuals[0]["height"] > 0
    assert Path(visuals[0]["image_path"]).is_file()


def test_ingestion_integration(sample_pdf, tmp_path):

    pages = extract_pdf(sample_pdf)

    chunks = chunk_pages(pages)

    visuals = render_pdf_pages(
        sample_pdf,
        output_dir=tmp_path / "visuals"
    )

    assert len(pages) == 1
    assert len(chunks) > 0
    assert len(visuals) == 1

    assert chunks[0]["paper_id"] == visuals[0]["paper_id"]

    assert chunks[0]["page_number"] == (
        visuals[0]["page_number"]
    )
