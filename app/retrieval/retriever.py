import json
from pathlib import Path

from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.vector_store import VectorStore


class Retriever:
    """Retrieve relevant research paper chunks."""

    def __init__(self):

        manifest_path = Path(
            "data/processed/embedding_manifest.json"
        )

        with manifest_path.open(
            "r", encoding="utf-8"
        ) as file:
            manifest = json.load(file)

        self.embedding_model = EmbeddingModel(
            model_name=manifest["model_name"]
        )

        self.store = VectorStore()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        query_vector = (
            self.embedding_model.embed_text(query)
        )

        return self.store.search(
            query_vector=query_vector,
            top_k=top_k,
            paper_id=paper_id
        )

    def close(self) -> None:

        self.store.close()
