from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

import numpy as np

from qdrant_client import QdrantClient, models


class VectorStore:
    """Persistent local Qdrant vector storage."""

    def __init__(
        self,
        storage_path: str = "qdrant_storage",
        collection_name: str = "researchiq_papers"
    ):

        Path(storage_path).mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = QdrantClient(
            path=storage_path
        )

        self.collection_name = collection_name

    def create_collection(
        self,
        dimension: int,
        reset: bool = False
    ) -> None:

        exists = self.client.collection_exists(
            self.collection_name
        )

        if exists and reset:
            self.client.delete_collection(
                self.collection_name
            )
            exists = False

        if not exists:

            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=dimension,
                    distance=models.Distance.COSINE
                )
            )

    def add_chunks(
        self,
        chunks: list[dict],
        vectors: np.ndarray,
        batch_size: int = 64
    ) -> None:

        if len(chunks) != len(vectors):
            raise ValueError(
                "Chunk and vector counts do not match"
            )

        if batch_size <= 0:
            raise ValueError("Invalid batch size")

        for start in range(
            0, len(chunks), batch_size
        ):

            end = start + batch_size

            points = []

            for chunk, vector in zip(
                chunks[start:end],
                vectors[start:end]
            ):

                point_id = str(uuid5(
                    NAMESPACE_URL,
                    chunk["chunk_id"]
                ))

                points.append(
                    models.PointStruct(
                        id=point_id,
                        vector=vector.tolist(),
                        payload=chunk
                    )
                )

            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True
            )

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 5,
        paper_id: str | None = None
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("Top-K must be positive")

        query_filter = None

        if paper_id is not None:

            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="paper_id",
                        match=models.MatchValue(
                            value=paper_id
                        )
                    )
                ]
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
            with_vectors=False
        )

        results = []

        for point in response.points:

            result = dict(point.payload or {})
            result["score"] = float(point.score)

            results.append(result)

        return results

    def count(self) -> int:

        response = self.client.count(
            collection_name=self.collection_name,
            exact=True
        )

        return response.count

    def close(self) -> None:

        self.client.close()
