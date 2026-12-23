import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from app.retrieval.sparse_search import tokenize


VISUAL_REFERENCE = re.compile(
    r"\b(figure|fig\.?|table)\s+(\d+[a-z]?)\b",
    re.IGNORECASE
)


class VisualRetriever:
    """Retrieve scientific figures and tables."""

    def __init__(
        self,
        metadata_path: str = (
            "data/processed/visual_evidence.json"
        )
    ):

        with Path(metadata_path).open(
            "r",
            encoding="utf-8"
        ) as file:

            self.records = json.load(file)

        if not self.records:
            raise ValueError(
                "No visual evidence available"
            )

        # 1. Full-content BM25 index

        self.tokenized_records = [
            tokenize(record["searchable_text"])
            for record in self.records
        ]

        self.token_sets = [
            set(tokens)
            for tokens in self.tokenized_records
        ]

        self.bm25 = BM25Okapi(
            self.tokenized_records
        )

        # 2. Caption-specific BM25 index

        self.tokenized_captions = [
            tokenize(record["caption"])
            for record in self.records
        ]

        self.caption_bm25 = BM25Okapi(
            self.tokenized_captions
        )

    def extract_visual_reference(
        self,
        query: str
    ) -> tuple:

        matches = list(
            VISUAL_REFERENCE.finditer(query)
        )

        # Avoid selecting a single reference
        # when several visuals are mentioned.

        if len(matches) != 1:
            return None, None

        match = matches[0]

        visual_type = (
            "table"
            if match.group(1).lower() == "table"
            else "figure"
        )

        visual_number = match.group(2).lower()

        return visual_type, visual_number

    def detect_visual_intent(
        self,
        query: str
    ) -> str | None:

        query = query.lower()

        # Architecture-related questions
        # generally require figures.

        if re.search(
            r"\b(architecture|diagram|flowchart)\b",
            query
        ):
            return "figure"

        return None

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        paper_id: str | None = None,
        visual_type: str | None = None
    ) -> list[dict]:

        # 1. Input validation

        if not query.strip():
            raise ValueError(
                "Query cannot be empty"
            )

        if top_k <= 0:
            raise ValueError(
                "Top-K must be positive"
            )

        if visual_type not in {
            None, "figure", "table"
        }:
            raise ValueError(
                "Invalid visual type"
            )

        if paper_id:
            paper_id = paper_id.strip().upper()

        # 2. Detect explicit visual references

        detected_type, visual_number = (
            self.extract_visual_reference(query)
        )

        if visual_type and detected_type:

            if visual_type != detected_type:
                return []

        # Priority:
        # Explicit filter > Numbered reference > Intent

        visual_type = (
            visual_type
            or detected_type
            or self.detect_visual_intent(query)
        )

        # 3. Normalize query

        normalized_query = re.sub(
            r"\bfig\.?\s+(?=\d)",
            "figure ",
            query,
            flags=re.IGNORECASE
        )

        query_tokens = tokenize(
            normalized_query
        )

        if not query_tokens:
            return []

        # 4. Calculate weighted BM25 scores

        content_scores = self.bm25.get_scores(
            query_tokens
        )

        caption_scores = self.caption_bm25.get_scores(
            query_tokens
        )

        scores = (
            0.4 * content_scores
            + 0.6 * caption_scores
        )

        query_terms = set(query_tokens)

        candidates = []

        # 5. Metadata filtering

        for index, record in enumerate(
            self.records
        ):

            # Exact paper filtering

            if paper_id:

                if record["paper_id"] != paper_id:
                    continue

            # Filter figures or tables

            if visual_type:

                if record["visual_type"] != visual_type:
                    continue

            # Match explicit visual numbers

            if visual_number:

                if (
                    str(record["visual_number"]).lower()
                    != visual_number
                ):
                    continue

            # Require keyword overlap unless an
            # exact visual reference is available.

            if not visual_number:

                if not query_terms.intersection(
                    self.token_sets[index]
                ):
                    continue

            # Exclude missing image files

            if not Path(
                record["image_path"]
            ).is_file():
                continue

            candidates.append(index)

        # 6. Rank eligible visual records

        ranked_indices = sorted(
            candidates,
            key=lambda index: (
                -scores[index],
                self.records[index]["visual_id"]
            )
        )[:top_k]

        results = []

        # 7. Return ranked visual evidence

        for index in ranked_indices:

            record = self.records[index].copy()

            record["score"] = float(
                scores[index]
            )

            record["score_type"] = (
                "weighted_visual_bm25"
            )

            results.append(record)

        return results
