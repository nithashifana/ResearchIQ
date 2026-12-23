import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi


STOP_WORDS = {
    "a", "an", "the", "is", "are", "was",
    "were", "what", "which", "who", "how",
    "does", "do", "did", "and", "or", "of",
    "to", "in", "for", "it", "its", "with",
    "on", "by", "be", "as", "at"
}


def tokenize(text: str) -> list[str]:

    tokens = re.findall(r"\w+", text.lower())

    return [
        token for token in tokens
        if token not in STOP_WORDS
    ]


class SparseSearch:
    """BM25 keyword retrieval over research chunks."""

    def __init__(
        self,
        chunks_path: str = "data/processed/chunks_token.json"
    ):

        with Path(chunks_path).open(
            "r", encoding="utf-8"
        ) as file:
            self.chunks = json.load(file)

        if not self.chunks:
            raise ValueError("No chunks available")

        self.tokenized_chunks = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.token_sets = [
            set(tokens)
            for tokens in self.tokenized_chunks
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_chunks
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("Top-K must be positive")

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        query_terms = set(query_tokens)

        candidates = []

        for index, chunk in enumerate(self.chunks):

            if paper_id and chunk["paper_id"] != paper_id:
                continue

            if not query_terms.intersection(
                self.token_sets[index]
            ):
                continue

            candidates.append(index)

        ranked_indices = sorted(
            candidates,
            key=lambda index: scores[index],
            reverse=True
        )[:top_k]

        results = []

        for index in ranked_indices:

            chunk = self.chunks[index].copy()

            chunk["score"] = float(scores[index])

            results.append(chunk)

        return results
