import re


def extract_citation_ids(answer: str) -> set[str]:
    """Extract text and visual citation identifiers."""

    citation_ids = set()

    groups = re.findall(
        r"\[([^\[\]]+)\]",
        answer
    )

    for group in groups:

        matches = re.findall(
            r"\b[SV]\d+\b",
            group
        )

        citation_ids.update(matches)

    return citation_ids
