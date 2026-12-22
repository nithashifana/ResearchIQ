import json
import logging
from pathlib import Path
from time import perf_counter

from app.ingestion.pdf_parser import extract_pdf
from app.ingestion.chunker import chunk_pages
from app.ingestion.visual_extractor import render_pdf_pages


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def save_json(data: list[dict], filename: str) -> None:
    """Save processed records into a JSON file."""

    output_path = PROCESSED_DIR / filename

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False
        )

    logging.info("Saved %s", output_path)


def main():

    start_time = perf_counter()

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pdf_files = sorted(RAW_DIR.glob("*.pdf"))

    if not pdf_files:
        logging.warning("No PDF files found in data/raw")
        return

    all_pages = []
    all_chunks = []
    all_visuals = []

    successful_papers = 0
    failed_papers = 0

    for pdf_path in pdf_files:

        logging.info("Processing %s", pdf_path.name)

        try:
            pages = extract_pdf(pdf_path)

            chunks = chunk_pages(
                pages,
                chunk_size=150,
                overlap=30
            )

            visuals = render_pdf_pages(
                pdf_path,
                dpi=150
            )

            all_pages.extend(pages)
            all_chunks.extend(chunks)
            all_visuals.extend(visuals)

            successful_papers += 1

            logging.info(
                "%s: %d pages, %d chunks, %d images",
                pdf_path.name,
                len(pages),
                len(chunks),
                len(visuals)
            )

        except Exception:
            failed_papers += 1
            logging.exception(
                "Failed to process %s",
                pdf_path.name
            )

    save_json(all_pages, "pages.json")
    save_json(all_chunks, "chunks.json")
    save_json(all_visuals, "visuals.json")

    elapsed_time = perf_counter() - start_time

    logging.info("----- Ingestion summary -----")
    logging.info("Successful papers: %d", successful_papers)
    logging.info("Failed papers: %d", failed_papers)
    logging.info("Total pages: %d", len(all_pages))
    logging.info("Total chunks: %d", len(all_chunks))
    logging.info("Total images: %d", len(all_visuals))
    logging.info("Processing time: %.2f seconds", elapsed_time)


if __name__ == "__main__":
    main()
