import json
import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from app.retrieval.vector_store import VectorStore


def main():

    data_dir = Path("data/processed")

    raw_chunks = (
        data_dir / "chunks_token.json"
    ).read_bytes()

    chunks = json.loads(raw_chunks)

    vectors = np.load(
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

    expected_shape = (
        len(chunks),
        manifest["embedding_dimension"]
    )

    if vectors.shape != expected_shape:
        raise ValueError("Invalid embedding shape")

    if not np.isfinite(vectors).all():
        raise ValueError("Invalid vector values")

    if not chunks:
        raise ValueError("No chunks available")

    store = VectorStore()

    try:

        start_time = perf_counter()

        store.create_collection(
            dimension=vectors.shape[1],
            reset=True
        )
        if store.count() != 0:
            raise RuntimeError(
                "Collection reset failed. "
                "Existing points remain in local storage."
            )

        store.add_chunks(
            chunks,
            vectors,
            batch_size=64
        )

        count = store.count()

        elapsed = perf_counter() - start_time

        if count != len(chunks):
            raise ValueError(
                "Indexed point count mismatch"
            )

        print("\n----- Qdrant Index Summary -----")
        print("Collection:", store.collection_name)
        print("Input chunks:", len(chunks))
        print("Indexed points:", count)
        print("Vector dimension:", vectors.shape[1])
        print("Distance metric: Cosine")
        print("Indexing time:", round(elapsed, 3))
        print("Storage: qdrant_storage/")

    finally:
        store.close()


if __name__ == "__main__":
    main()
