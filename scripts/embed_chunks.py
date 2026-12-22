import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from app.retrieval.embeddings import EmbeddingModel


def main():

    processed_dir = Path("data/processed")

    chunks_path = (
        processed_dir / "chunks_token.json"
    )

    raw_data = chunks_path.read_bytes()

    chunks = json.loads(raw_data)

    texts = [chunk["text"] for chunk in chunks]

    if not texts:
        raise ValueError("No chunks found")

    model = EmbeddingModel()

    start_time = perf_counter()

    vectors = model.embed_batch(
        texts,
        batch_size=16
    )

    elapsed_time = perf_counter() - start_time

    vectors = np.asarray(vectors, dtype=np.float32)

    expected_shape = (
        len(chunks),
        model.get_dimension()
    )

    if vectors.shape != expected_shape:
        raise ValueError("Unexpected embedding shape")

    if not np.isfinite(vectors).all():
        raise ValueError("Invalid embedding values")

    norms = np.linalg.norm(vectors, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError("Embeddings are not normalized")

    output_path = (
        processed_dir / "embeddings.npy"
    )

    np.save(output_path, vectors)

    manifest = {
        "model_name": model.model_name,
        "chunk_count": len(chunks),
        "embedding_dimension": vectors.shape[1],
        "normalized": True,
        "chunks_sha256": hashlib.sha256(
            raw_data
        ).hexdigest()
    }

    manifest_path = (
        processed_dir / "embedding_manifest.json"
    )

    with manifest_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(manifest, file, indent=2)

    print("\n----- Embedding Summary -----")
    print("Total chunks:", len(chunks))
    print("Embedding shape:", vectors.shape)
    print("Data type:", vectors.dtype)
    print("All vectors normalized: True")
    print("Embedding time:", round(elapsed_time, 2))
    print("Chunks per second:", round(
        len(chunks) / elapsed_time, 2
    ))
    print("File size (MiB):", round(
        output_path.stat().st_size / 1024**2, 3
    ))
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
