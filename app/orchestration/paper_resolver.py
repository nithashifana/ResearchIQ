import re


PAPER_ALIASES = {
    "P01": [
        "question decomposition for retrieval-augmented generation",
        "question decomposition paper"
    ],
    "P02": [
        "MS-RAG",
        "MS RAG",
        "multi-semantic RAG",
        "multi-semantic retrieval-augmented generation"
    ],
    "P03": [
        "InfoGain-RAG",
        "InfoGain RAG",
        "information gain RAG"
    ],
    "P04": [
        "How Does Knowledge Selection Help",
        "knowledge selection paper"
    ],
    "P05": [
        "ParetoRAG",
        "Pareto RAG"
    ],
    "P06": [
        "Stronger Baselines",
        "long-context language models paper"
    ],
    "P07": [
        "MAIN-RAG",
        "MAIN RAG",
        "multi-agent filtering RAG"
    ],
    "P08": [
        "LiveRAG",
        "LiveRAG Challenge",
        "Hybrid RAG with Dynamic Test Sets"
    ]
}


class PaperResolver:
    """Identify research papers mentioned in a query."""

    def __init__(self):

        self.patterns = {}

        for paper_id, aliases in PAPER_ALIASES.items():

            terms = [paper_id] + aliases

            pattern = "|".join(
                re.escape(term)
                for term in terms
            )

            self.patterns[paper_id] = re.compile(
                rf"(?<!\w)(?:{pattern})(?!\w)",
                re.IGNORECASE
            )

    def resolve(self, query: str) -> list[str]:

        if not query.strip():
            return []

        matches = []

        for paper_id, pattern in self.patterns.items():

            match = pattern.search(query)

            if match:
                matches.append(
                    (match.start(), paper_id)
                )

        matches.sort()

        return [
            paper_id
            for _, paper_id in matches
        ]
