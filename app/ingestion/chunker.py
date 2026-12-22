def chunk_pages(
    pages: list[dict],
    chunk_size: int = 150,
    overlap: int = 30
) -> list[dict]:
    """Split page text into overlapping word-based chunks."""

    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError(
            "Overlap must be between 0 and chunk_size - 1"
        )

    chunks = []
    step = chunk_size - overlap

    for page in pages:

        words = page["text"].split()

        if not words:
            continue

        for index, start in enumerate(
            range(0, len(words), step)
        ):

            end = min(start + chunk_size, len(words))

            chunk_text = " ".join(words[start:end])

            chunk_id = (
                f"{page['paper_id']}_"
                f"p{page['page_number']}_"
                f"c{index}"
            )

            chunk_record = {
                "chunk_id": chunk_id,
                "paper_id": page["paper_id"],
                "source": page["source"],
                "title": page.get("title", ""),
                "page_number": page["page_number"],
                "text": chunk_text,
                "word_count": end - start,
                "start_word": start,
                "end_word": end
            }

            chunks.append(chunk_record)

            if end == len(words):
                break

    return chunks
