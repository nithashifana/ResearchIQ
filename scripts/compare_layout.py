from pathlib import Path
from time import perf_counter

import pymupdf

from app.ingestion.layout_parser import (
    extract_layout_text
)


def main():

    test_pages = [
        ("P08.pdf", 2),
        ("P05.pdf", 2),
        ("P01.pdf", 1)
    ]

    output_dir = Path("data/processed/layout_preview")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for filename, page_number in test_pages:

        pdf_path = Path("data/raw") / filename

        with pymupdf.open(pdf_path) as document:

            page = document[page_number - 1]

            start = perf_counter()

            old_text = page.get_text(
                "text",
                sort=True
            )

            old_time = perf_counter() - start

            start = perf_counter()

            new_text = extract_layout_text(page)

            new_time = perf_counter() - start

            prefix = (
                f"{pdf_path.stem}_p{page_number}"
            )

            old_path = output_dir / (
                f"{prefix}_old.txt"
            )

            new_path = output_dir / (
                f"{prefix}_new.txt"
            )

            old_path.write_text(
                old_text,
                encoding="utf-8"
            )

            new_path.write_text(
                new_text,
                encoding="utf-8"
            )

            print("\n" + "=" * 60)

            print(
                f"Paper: {filename} | "
                f"Page: {page_number}"
            )

            print("\n----- OLD EXTRACTION -----\n")

            print(old_text[:1500])

            print("\n----- NEW EXTRACTION -----\n")

            print(new_text[:1500])

            print("\n----- METRICS -----")

            print(
                "Old word count:",
                len(old_text.split())
            )

            print(
                "New word count:",
                len(new_text.split())
            )

            print(
                f"Old extraction: "
                f"{old_time * 1000:.3f} ms"
            )

            print(
                f"New extraction: "
                f"{new_time * 1000:.3f} ms"
            )

            print("Saved:", old_path)
            print("Saved:", new_path)


if __name__ == "__main__":
    main()
