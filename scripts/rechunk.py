import json
from pathlib import Path
from time import perf_counter

from app.ingestion.token_chunker import chunk_pages_by_tokens
from app.retrieval.embeddings import EmbeddingModel


def main():

    start_time = perf_counter()

    processed_dir = Path("data/processed")

    pages_path = processed_dir / "pages.json"

    with pages_path.open("r", encoding="utf-8") as file:
        pages = json.load(file)

    model = EmbeddingModel()

    tokenizer = model.model.tokenizer
    limit = model.model.max_seq_length

    chunks = chunk_pages_by_tokens(
        pages=pages,
        tokenizer=tokenizer,
        chunk_size=220,
        overlap=40,
        max_length=limit
    )

    if not chunks:
        raise ValueError("No chunks generated")

    lengths = [c["token_count"] for c in chunks]

    oversized = sum(n > limit for n in lengths)

    if oversized:
        raise ValueError("Oversized chunks detected")

    output_path = processed_dir / "chunks_token.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("----- Token Chunking Summary -----")
    print("Total pages:", len(pages))
    print("Total chunks:", len(chunks))
    print("Model token limit:", limit)
    print("Largest token count:", max(lengths))
    print("Smallest token count:", min(lengths))
    print("Average tokens:", round(
        sum(lengths) / len(lengths), 2
    ))
    print("Chunks exceeding limit:", oversized)
    print("Processing time:", round(
        perf_counter() - start_time, 2
    ), "seconds")
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
