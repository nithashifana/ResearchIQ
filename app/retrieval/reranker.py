from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class Reranker:
    """Rerank candidate passages using a cross-encoder."""

    def __init__(self, model_name: str = MODEL_NAME):

        self.model = CrossEncoder(
            model_name,
            device="cpu"
        )

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_k: int = 5
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("Top-K must be positive")

        if not candidates:
            return []

        pairs = [
            (query, candidate["text"])
            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs,
            batch_size=8,
            show_progress_bar=False
        )

        results = []

        for candidate, score in zip(candidates, scores):

            result = candidate.copy()

            result["retrieval_score"] = result["score"]

            result["score"] = float(score)

            result["score_type"] = "cross_encoder"

            results.append(result)

        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        return results[:top_k]
