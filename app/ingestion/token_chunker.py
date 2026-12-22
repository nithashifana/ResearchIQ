def chunk_pages_by_tokens(
    pages: list[dict],
    tokenizer,
    chunk_size: int = 220,
    overlap: int = 40,
    max_length: int = 256
) -> list[dict]:
    """Split pages using the embedding model's tokenizer."""

    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("Invalid chunk size or overlap")

    special_tokens = tokenizer.num_special_tokens_to_add(
        pair=False
    )

    if chunk_size + special_tokens > max_length:
        raise ValueError("Chunk size exceeds model limit")

    chunks = []

    for page in pages:

        text = page["text"]

        if not text.strip():
            continue

        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
            verbose=False
        )

        offsets = encoded["offset_mapping"]

        start = 0
        index = 0

        while start < len(offsets):

            end = min(start + chunk_size, len(offsets))

            # Preserve original text using character offsets.
            while end > start:

                start_char = offsets[start][0]
                end_char = offsets[end - 1][1]

                chunk_text = text[start_char:end_char]

                token_count = len(tokenizer.encode(
                    chunk_text,
                    add_special_tokens=True,
                    truncation=False,
                    verbose=False
                ))

                if token_count <= max_length:
                    break

                end -= 1

            if end <= start:
                raise ValueError("Unable to create valid chunk")

            chunks.append({
                "chunk_id": (
                    f"{page['paper_id']}_"
                    f"p{page['page_number']}_"
                    f"t{index}"
                ),
                "paper_id": page["paper_id"],
                "source": page["source"],
                "title": page.get("title", ""),
                "page_number": page["page_number"],
                "text": chunk_text,
                "word_count": len(chunk_text.split()),
                "token_count": token_count,
                "start_token": start,
                "end_token": end,
                "start_char": start_char,
                "end_char": end_char,
                "chunking_strategy": "token_window"
            })

            if end == len(offsets):
                break

            start = max(start + 1, end - overlap)
            index += 1

    return chunks
