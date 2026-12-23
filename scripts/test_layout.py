from pathlib import Path

import pymupdf


def main():

    pdf_path = Path("data/raw/P08.pdf")

    with pymupdf.open(pdf_path) as document:

        # Inspect page 2 (zero-based index 1).
        page = document[1]

        print("Page width:", page.rect.width)
        print("Page height:", page.rect.height)

        midpoint = page.rect.width / 2

        print("Page midpoint:", midpoint)

        blocks = page.get_text("blocks", sort=False)

        print("\n========== TEXT BLOCKS ==========")

        for block in blocks:

            x0, y0, x1, y1, text, block_no, block_type = block[:7]

            # Ignore non-text blocks.
            if block_type != 0:
                continue

            if x1 <= midpoint:
                column = "LEFT"

            elif x0 >= midpoint:
                column = "RIGHT"

            else:
                column = "CROSS-MIDPOINT"

            print(f"\nBlock: {block_no}")
            print(f"Column: {column}")

            print(
                f"Coordinates: "
                f"({x0:.1f}, {y0:.1f}, "
                f"{x1:.1f}, {y1:.1f})"
            )

            print(
                "Text:",
                " ".join(text.split())[:180]
            )


if __name__ == "__main__":
    main()
