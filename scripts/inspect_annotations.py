import json
from pathlib import Path


def main():

    chunks = json.loads(
        Path(
            "data/processed/chunks_token.json"
        ).read_text(encoding="utf-8")
    )

    cases = json.loads(
        Path(
            "evaluation/retrieval_cases.json"
        ).read_text(encoding="utf-8")
    )

    chunk_map = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    missing_count = 0
    annotation_count = 0

    for index, case in enumerate(
        cases,
        start=1
    ):

        print("\n" + "=" * 70)

        print(
            f"Question {index}: "
            f"{case['question']}"
        )

        for chunk_id in case["relevant_chunks"]:

            annotation_count += 1

            print("\nChunk:", chunk_id)

            chunk = chunk_map.get(chunk_id)

            if chunk is None:

                print("Status: MISSING")

                missing_count += 1

                continue

            print(
                "Status: EXISTS — relevance unverified"
            )

            print("Paper:", chunk["paper_id"])
            print("Page:", chunk["page_number"])

            print("\nEvidence:")
            print(chunk["text"])

    print("\n========== ANNOTATION SUMMARY ==========")

    print("Evaluation questions:", len(cases))
    print("Current chunks:", len(chunks))
    print("Annotated chunk references:", annotation_count)
    print("Missing references:", missing_count)
    print(
        "Existing references:",
        annotation_count - missing_count
    )

    print(
        "\nExisting IDs still require "
        "manual relevance verification."
    )


if __name__ == "__main__":
    main()
