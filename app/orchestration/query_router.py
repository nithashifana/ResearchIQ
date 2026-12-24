import re


class QueryRouter:
    """Route research questions to suitable workflows."""

    ROUTES = {
        "text",
        "visual",
        "comparison",
        "research_gap"
    }

    VISUAL_PATTERN = re.compile(
        r"\b(figures?|fig\.?|tables?|charts?|"
        r"diagrams?|flowcharts?|graphs?|architecture)\b",
        re.IGNORECASE
    )

    COMPARISON_PATTERN = re.compile(
        r"\b(compare|comparison|contrast|versus|vs|"
        r"differences?|similarities?|better than)\b",
        re.IGNORECASE
    )

    GAP_PATTERN = re.compile(
        r"\b(research gaps?|future work|future research|"
        r"open problems?|unexplored|research opportunities|"
        r"research directions?)\b",
        re.IGNORECASE
    )

    def route(self, query: str) -> str:

        query = query.strip()

        if not query:
            raise ValueError("Question cannot be empty")

        if len(query) > 1000:
            raise ValueError("Question is too long")

        if self.VISUAL_PATTERN.search(query):
            return "visual"

        if self.GAP_PATTERN.search(query):
            return "research_gap"

        if self.COMPARISON_PATTERN.search(query):
            return "comparison"

        return "text"
