import json
from pathlib import Path
from collections import Counter


def load_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8")
    )


def main():

    cases = load_json(
        "evaluation/end_to_end_cases.json"
    )

    chunks = load_json(
        "data/processed/chunks_token.json"
    )

    visuals = load_json(
        "data/processed/visual_evidence.json"
    )

    chunk_ids = {
        chunk["chunk_id"] for chunk in chunks
    }

    visual_ids = {
        visual["visual_id"] for visual in visuals
    }

    errors = []

    for case in cases:

        for cid in case.get("reference_chunks", []):

            if cid not in chunk_ids:

                errors.append(
                    f"{case['id']}: Missing chunk {cid}"
                )

        for vid in case.get("reference_visuals", []):

            if vid not in visual_ids:

                errors.append(
                    f"{case['id']}: Missing visual {vid}"
                )

    print("Total questions:", len(cases))

    print("\nCategory distribution:")

    for category, count in Counter(
        case["category"] for case in cases
    ).items():

        print(f"{category}: {count}")

    print("\nMissing references:", len(errors))

    for error in errors:

        print(error)

    if errors:

        raise RuntimeError(
            "Evaluation validation failed"
        )

    print("\nDataset validation PASSED")


if __name__ == "__main__":
    main()
