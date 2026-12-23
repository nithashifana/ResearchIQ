import pymupdf


def extract_layout_text(page: pymupdf.Page) -> str:
    """Extract text while respecting two-column page layouts."""

    blocks = [
        block
        for block in page.get_text("blocks", sort=False)
        if block[6] == 0 and block[4].strip()
    ]

    if not blocks:
        return ""

    # Fallback for rotated pages.
    if page.rotation != 0:
        return page.get_text("text", sort=True)

    width = page.rect.width
    midpoint = width / 2

    left = []
    right = []
    spanning = []

    # 1. Classify blocks by horizontal position.

    for block in blocks:

        x0, y0, x1, y1 = block[:4]

        if x1 <= midpoint:
            left.append(block)

        elif x0 >= midpoint:
            right.append(block)

        else:
            spanning.append(block)

    # 2. Detect whether both columns contain
    # substantial text.

    left_body = [
        block for block in left
        if block[2] - block[0] >= width * 0.20
    ]

    right_body = [
        block for block in right
        if block[2] - block[0] >= width * 0.20
    ]

    two_columns = False

    if left_body and right_body:

        overlap = (
            min(
                max(b[3] for b in left_body),
                max(b[3] for b in right_body)
            )
            -
            max(
                min(b[1] for b in left_body),
                min(b[1] for b in right_body)
            )
        )

        two_columns = overlap > 0

    # 3. Handle single-column pages.

    if not two_columns:

        ordered = sorted(
            blocks,
            key=lambda block: (block[1], block[0])
        )

        return "\n\n".join(
            block[4].strip()
            for block in ordered
        )

    # 4. Sort each column vertically.

    left.sort(key=lambda block: block[1])
    right.sort(key=lambda block: block[1])
    spanning.sort(key=lambda block: block[1])

    ordered = []

    # 5. Preserve full-width blocks as boundaries.

    for full_block in spanning:

        boundary = full_block[1]

        left_before = [
            block for block in left
            if block[1] < boundary
        ]

        right_before = [
            block for block in right
            if block[1] < boundary
        ]

        ordered.extend(left_before)
        ordered.extend(right_before)
        ordered.append(full_block)

        left = [
            block for block in left
            if block[1] >= boundary
        ]

        right = [
            block for block in right
            if block[1] >= boundary
        ]

    # 6. Append remaining column content.

    ordered.extend(left)
    ordered.extend(right)

    # 7. Reconstruct the page text.

    return "\n\n".join(
        block[4].strip()
        for block in ordered
    )
