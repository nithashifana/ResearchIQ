import re
from pathlib import Path

import pymupdf


CAPTION_PATTERN = re.compile(
    r"^\s*(Figure|Fig\.?|Table)\s+(\d+[a-z]?)\s*[:.]",
    re.IGNORECASE | re.MULTILINE
)


def main():

    test_pages = [
        ("P01.pdf", 1),
        ("P05.pdf", 2),
        ("P08.pdf", 2),
        ("P08.pdf", 3)
    ]

    for filename, page_number in test_pages:

        pdf_path = Path("data/raw") / filename

        with pymupdf.open(pdf_path) as document:

            page = document[page_number - 1]

            print("\n" + "=" * 60)

            print(
                f"Paper: {filename} | "
                f"Page: {page_number}"
            )

            # 1. Embedded images

            images = page.get_images(full=True)

            print(
                "\nEmbedded image resources:",
                len(images)
            )

            # 2. Vector drawings

            drawings = page.get_drawings()

            print(
                "Vector drawing paths:",
                len(drawings)
            )

            # 3. Figure and table captions

            print("\nDetected captions:")

            blocks = page.get_text(
                "blocks",
                sort=False
            )

            caption_count = 0

            for block in blocks:

                if block[6] != 0:
                    continue

                text = block[4].strip()

                for match in CAPTION_PATTERN.finditer(text):

                    caption_count += 1

                    caption = " ".join(
                        text[match.start():].split()
                    )

                    bbox = tuple(
                        round(value, 1)
                        for value in block[:4]
                    )

                    print("\nCaption:", caption[:500])
                    print("Block bounding box:", bbox)

            print("\nTotal caption matches:", caption_count)

            # 4. Detect tables

            try:

                tables = page.find_tables().tables

                print(
                    "\nDetected tables:",
                    len(tables)
                )

                for index, table in enumerate(
                    tables,
                    start=1
                ):

                    print(f"\nTable {index}")

                    print(
                        "Bounding box:",
                        table.bbox
                    )

                    print(
                        "Rows:",
                        table.row_count
                    )

                    print(
                        "Columns:",
                        table.col_count
                    )

                    rows = table.extract()

                    for row in rows[:3]:

                        print(row)

            except Exception as error:

                print(
                    "Table detection failed:",
                    type(error).__name__,
                    str(error)
                )


if __name__ == "__main__":
    main()
