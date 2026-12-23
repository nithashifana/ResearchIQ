import re
from pathlib import Path

import pymupdf


CAPTION_PATTERN = re.compile(
    r"^\s*(Figure|Fig\.?|Table)\s+(\d+[a-z]?)\s*[:.]",
    re.IGNORECASE | re.MULTILINE
)


def extract_captions(page):

    captions = []

    blocks = page.get_text("blocks", sort=False)

    for block in blocks:

        if block[6] != 0:
            continue

        text = block[4].strip()

        matches = list(
            CAPTION_PATTERN.finditer(text)
        )

        for index, match in enumerate(matches):

            end = (
                matches[index + 1].start()
                if index + 1 < len(matches)
                else len(text)
            )

            caption = " ".join(
                text[match.start():end].split()
            )

            visual_type = (
                "table"
                if match.group(1).lower() == "table"
                else "figure"
            )

            captions.append({
                "visual_type": visual_type,
                "visual_number": match.group(2).lower(),
                "caption": caption,
                "caption_bbox": list(block[:4]),
                "block_number": block[5]
            })

    return captions


def horizontal_overlap(rect1, rect2):

    return max(
        0.0,
        min(rect1.x1, rect2.x1)
        - max(rect1.x0, rect2.x0)
    )


def get_nearby_text(page, caption, max_chars=1500):

    caption_rect = pymupdf.Rect(
        caption["caption_bbox"]
    )

    candidates = []

    for block in page.get_text("blocks"):

        if block[6] != 0:
            continue

        if block[5] == caption["block_number"]:
            continue

        rect = pymupdf.Rect(block[:4])

        if horizontal_overlap(
            rect, caption_rect
        ) <= 0:
            continue

        distance = max(
            0.0,
            caption_rect.y0 - rect.y1,
            rect.y0 - caption_rect.y1
        )

        if distance <= 120:

            candidates.append((
                distance,
                " ".join(block[4].split())
            ))

    candidates.sort(key=lambda item: item[0])

    return "\n".join(
        text for _, text in candidates
    )[:max_chars]


def find_matching_table(caption, tables, used):

    caption_rect = pymupdf.Rect(
        caption["caption_bbox"]
    )

    candidates = []

    for index, table in enumerate(tables):

        if index in used:
            continue

        rect = pymupdf.Rect(table.bbox)

        overlap = horizontal_overlap(
            rect, caption_rect
        )

        min_width = min(
            rect.width,
            caption_rect.width
        )

        if min_width <= 0:
            continue

        if overlap / min_width < 0.5:
            continue

        distance = max(
            0.0,
            caption_rect.y0 - rect.y1,
            rect.y0 - caption_rect.y1
        )

        if distance <= 60:
            candidates.append((distance, index))

    if not candidates:
        return None

    return min(candidates)[1]


def find_figure_region(page, caption):

    # Complex vector figures use page fallback.
    if page.get_drawings():
        return None

    caption_rect = pymupdf.Rect(
        caption["caption_bbox"]
    )

    candidates = []

    for image in page.get_image_info():

        rect = pymupdf.Rect(image["bbox"])

        # Ignore very small graphics.
        if rect.width < 50 or rect.height < 30:
            continue

        overlap = horizontal_overlap(
            rect, caption_rect
        )

        min_width = min(
            rect.width,
            caption_rect.width
        )

        if min_width <= 0:
            continue

        if overlap / min_width < 0.5:
            continue

        # Figure expected above its caption.
        distance = caption_rect.y0 - rect.y1

        if 0 <= distance <= 60:

            candidates.append((
                distance,
                rect
            ))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])

    # Avoid guessing when multiple images qualify.
    if len(candidates) != 1:
        return None

    return candidates[0][1]


def table_to_text(rows):

    return "\n".join(
        " | ".join(
            str(cell or "").replace("\n", " ")
            for cell in row
        )
        for row in rows
    )


def extract_page_visuals(
    page,
    paper_id,
    output_dir,
    dpi=150
):

    captions = extract_captions(page)

    if not captions:
        return []

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    page_number = page.number + 1

    tables = []

    # Detect tables only when required.
    if any(
        c["visual_type"] == "table"
        for c in captions
    ):

        try:
            tables = page.find_tables().tables

        except Exception as error:
            print("Table detection warning:", error)

    used_tables = set()
    records = []
    used_ids = set()

    for caption in captions:

        visual_type = caption["visual_type"]
        visual_number = caption["visual_number"]

        base_id = (
            f"{paper_id}_p{page_number}_"
            f"{visual_type}_{visual_number}"
        )

        visual_id = base_id
        suffix = 2

        while visual_id in used_ids:

            visual_id = f"{base_id}_{suffix}"
            suffix += 1

        used_ids.add(visual_id)

        region = None
        table_rows = []

        extraction_method = "page_fallback"

        # 1. Locate tables.

        if visual_type == "table":

            table_index = find_matching_table(
                caption,
                tables,
                used_tables
            )

            if table_index is not None:

                table = tables[table_index]

                used_tables.add(table_index)

                region = pymupdf.Rect(table.bbox)

                extraction_method = "table_crop"

                try:
                    table_rows = table.extract()

                except Exception as error:
                    print("Table text warning:", error)

        # 2. Locate simple embedded figures.

        else:

            try:

                region = find_figure_region(
                    page,
                    caption
                )

                if region is not None:

                    extraction_method = "figure_crop"

            except Exception as error:

                print("Figure detection warning:", error)

        # 3. Render the visual.

        if region is not None:

            # Include its caption in the crop.
            region = region | pymupdf.Rect(
                caption["caption_bbox"]
            )

            region = pymupdf.Rect(
                region.x0 - 5,
                region.y0 - 5,
                region.x1 + 5,
                region.y1 + 5
            )

            region = region & page.rect

        image_path = output_dir / (
            f"{visual_id}.png"
        )

        try:

            if region is not None:

                pixmap = page.get_pixmap(
                    dpi=dpi,
                    clip=region,
                    alpha=False
                )

                pixmap.save(str(image_path))

            else:

                # Reuse one full-page image.
                image_path = output_dir / (
                    f"page_{page_number:03d}.png"
                )

                if not image_path.exists():

                    pixmap = page.get_pixmap(
                        dpi=dpi,
                        alpha=False
                    )

                    pixmap.save(str(image_path))

        except Exception as error:

            print(
                f"Rendering failed for {visual_id}:",
                error
            )

            continue

        # 4. Build searchable representation.

        nearby_text = get_nearby_text(
            page,
            caption
        )

        table_text = table_to_text(table_rows)

        searchable_text = "\n".join([
            f"{visual_type} {visual_number}",
            caption["caption"],
            table_text,
            nearby_text
        ]).strip()

        records.append({
            "visual_id": visual_id,
            "paper_id": paper_id,
            "source": f"{paper_id}.pdf",
            "page_number": page_number,
            "visual_type": visual_type,
            "visual_number": visual_number,
            "caption": caption["caption"],
            "caption_bbox": caption["caption_bbox"],
            "bbox": (
                list(region)
                if region is not None
                else list(page.rect)
            ),
            "image_path": image_path.as_posix(),
            "extraction_method": extraction_method,
            "table_rows": table_rows,
            "nearby_text": nearby_text,
            "searchable_text": searchable_text
        })

    return records
