import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:
    """Generate text embeddings using a local model."""

    def __init__(self, model_name: str = MODEL_NAME):

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

    def embed_text(self, text: str) -> np.ndarray:
        """Generate an embedding for a single text."""

        if not text.strip():
            raise ValueError("Text cannot be empty")

        return self.model.encode(
            text,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

    def embed_batch(
        self,
        texts: list[str],
        batch_size: int = 16
    ) -> np.ndarray:
        """Generate embeddings for multiple texts."""

        if not texts:
            raise ValueError("Text list cannot be empty")

        if any(not text.strip() for text in texts):
            raise ValueError("Texts cannot be empty")

        return self.model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True
        )

    def get_dimension(self) -> int:
        """Return the embedding vector dimension."""

        dimension = self.model.get_embedding_dimension()
        

        if dimension is None:
            raise ValueError("Unknown embedding dimension")

        return dimension
