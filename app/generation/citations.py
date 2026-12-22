import re


def extract_citation_ids(answer: str) -> set[str]:
    """Extract individual and grouped citation IDs."""

    citation_groups = re.findall(
        r"\[([^\[\]]+)\]",
        answer
    )

    citation_ids = set()

    for group in citation_groups:

        ids = re.findall(r"\bS\d+\b", group)

        citation_ids.update(ids)

    return citation_ids
