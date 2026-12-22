from pathlib import Path

import pymupdf


def render_pdf_pages(
    pdf_path: str | Path,
    output_dir: str | Path = "data/visuals",
    dpi: int = 150
) -> list[dict]:
    """Render PDF pages as images with source metadata."""

    pdf_path = Path(pdf_path)

    if not pdf_path.is_file():
        raise FileNotFoundError(
            f"PDF not found: {pdf_path}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported")

    if dpi <= 0:
        raise ValueError("DPI must be positive")

    paper_dir = Path(output_dir) / pdf_path.stem

    paper_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    visual_records = []

    with pymupdf.open(pdf_path) as document:

        if document.needs_pass:
            raise ValueError("Encrypted PDF is unsupported")

        for page_number, page in enumerate(
            document, start=1
        ):

            image_path = (
                paper_dir /
                f"page_{page_number:03d}.png"
            )

            pixmap = page.get_pixmap(
                dpi=dpi,
                alpha=False
            )

            pixmap.save(str(image_path))

            visual_record = {
                "visual_id": (
                    f"{pdf_path.stem}_p{page_number}"
                ),
                "paper_id": pdf_path.stem,
                "source": pdf_path.name,
                "page_number": page_number,
                "image_path": image_path.as_posix(),
                "width": pixmap.width,
                "height": pixmap.height,
                "dpi": dpi,
                "file_size_bytes": image_path.stat().st_size
            }

            visual_records.append(visual_record)

    return visual_records
