import json
import hashlib
from pathlib import Path

import numpy as np

from app.retrieval.embeddings import EmbeddingModel


class SemanticSearch:
    """Exact semantic search using normalized vectors."""

    def __init__(
        self,
        data_dir: str = "data/processed"
    ):

        data_dir = Path(data_dir)

        raw_chunks = (
            data_dir / "chunks_token.json"
        ).read_bytes()

        self.chunks = json.loads(raw_chunks)

        self.vectors = np.load(
            data_dir / "embeddings.npy",
            allow_pickle=False
        )

        with (
            data_dir / "embedding_manifest.json"
        ).open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        current_hash = hashlib.sha256(
            raw_chunks
        ).hexdigest()

        if current_hash != manifest["chunks_sha256"]:
            raise ValueError(
                "Chunks changed. Regenerate embeddings."
            )

        self.model = EmbeddingModel(
            model_name=manifest["model_name"]
        )

        expected_shape = (
            len(self.chunks),
            self.model.get_dimension()
        )

        if self.vectors.shape != expected_shape:
            raise ValueError("Embedding shape mismatch")

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("Top-K must be positive")

        query_vector = self.model.embed_text(query)

        # Dot product equals cosine similarity
        # when both vectors are normalized.
        scores = self.vectors @ query_vector

        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []

        for index in top_indices:

            chunk = self.chunks[int(index)].copy()

            chunk["score"] = float(scores[index])

            results.append(chunk)

        return results
