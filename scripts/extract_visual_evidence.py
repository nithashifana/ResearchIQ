import json
from pathlib import Path
from collections import Counter
from time import perf_counter

import pymupdf

from app.ingestion.visual_evidence import (
    extract_page_visuals
)


def main():

    raw_dir = Path("data/raw")

    output_dir = Path(
        "data/visuals/evidence"
    )

    metadata_path = Path(
        "data/processed/visual_evidence.json"
    )

    metadata_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pdf_files = sorted(
        raw_dir.glob("*.pdf")
    )

    if not pdf_files:

        raise ValueError(
            "No research papers found."
        )

    all_records = []
    failed_pages = 0

    start = perf_counter()

    for pdf_path in pdf_files:

        paper_id = pdf_path.stem

        print(
            f"\nProcessing: {pdf_path.name}"
        )

        paper_records = []

        try:

            with pymupdf.open(pdf_path) as document:

                for page in document:

                    try:

                        records = extract_page_visuals(
                            page=page,
                            paper_id=paper_id,
                            output_dir=(
                                output_dir / paper_id
                            )
                        )

                        paper_records.extend(records)

                    except Exception as error:

                        failed_pages += 1

                        print(
                            f"Page {page.number + 1} "
                            f"failed: {error}"
                        )

        except Exception as error:

            print(
                f"Paper processing failed: {error}"
            )

        all_records.extend(paper_records)

        counts = Counter(
            record["visual_type"]
            for record in paper_records
        )

        print(
            "Figures:",
            counts["figure"]
        )

        print(
            "Tables:",
            counts["table"]
        )

        print(
            "Total visual records:",
            len(paper_records)
        )

    metadata_path.write_text(
        json.dumps(
            all_records,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    visual_types = Counter(
        record["visual_type"]
        for record in all_records
    )

    methods = Counter(
        record["extraction_method"]
        for record in all_records
    )

    papers_with_visuals = {
        record["paper_id"]
        for record in all_records
    }

    missing_images = sum(
        not Path(record["image_path"]).exists()
        for record in all_records
    )

    elapsed = perf_counter() - start

    print("\n========== VISUAL BENCHMARK ==========")

    print("Papers processed:", len(pdf_files))

    print(
        "Papers with visual evidence:",
        len(papers_with_visuals)
    )

    print("Figure records:", visual_types["figure"])
    print("Table records:", visual_types["table"])

    print(
        "Total visual records:",
        len(all_records)
    )

    print(
        "Individual figure crops:",
        methods["figure_crop"]
    )

    print(
        "Individual table crops:",
        methods["table_crop"]
    )

    print(
        "Page fallbacks:",
        methods["page_fallback"]
    )

    print("Failed pages:", failed_pages)
    print("Missing images:", missing_images)

    print(
        f"Extraction time: {elapsed:.2f}s"
    )

    print("Metadata saved:", metadata_path)


if __name__ == "__main__":
    main()
