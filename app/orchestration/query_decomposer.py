import re

from app.orchestration.paper_resolver import PAPER_ALIASES


def build_paper_query(query: str, paper_id: str) -> str:
    """Generate a focused retrieval query for one paper."""

    if paper_id not in PAPER_ALIASES:
        raise ValueError("Invalid paper ID")

    focused_query = query

    # Remove paper names from the original question.

    for pid, aliases in PAPER_ALIASES.items():

        terms = sorted(
            [pid] + aliases,
            key=len,
            reverse=True
        )

        for term in terms:

            focused_query = re.sub(
                rf"(?<!\w){re.escape(term)}(?!\w)",
                " ",
                focused_query,
                flags=re.IGNORECASE
            )

    # Remove comparison-related words.

    focused_query = re.sub(
        r"\b(compare|comparison|contrast|versus|vs|"
        r"differences?|similarities?)\b",
        " ",
        focused_query,
        flags=re.IGNORECASE
    )

    focused_query = " ".join(focused_query.split())

    paper_name = PAPER_ALIASES[paper_id][0]

    return (
        f"{paper_name} method framework retrieval approach "
        f"{focused_query}"
    ).strip()

def build_gap_query(query: str) -> str:
    """Prioritize limitations and future research evidence."""

    return (
        f"{query} limitations future work "
        "challenges conclusion future directions "
        "unresolved problems"
    )
