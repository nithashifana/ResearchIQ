import numpy as np
import pytest

from app.retrieval.similarity import cosine_similarity
from app.retrieval.vector_store import VectorStore


def test_identical_vectors():

    a = np.array([1.0, 2.0])

    assert cosine_similarity(a, a) == pytest.approx(1.0)


def test_orthogonal_vectors():

    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_opposite_vectors():

    a = np.array([1.0, 0.0])
    b = np.array([-1.0, 0.0])

    assert cosine_similarity(a, b) == pytest.approx(-1.0)


def test_zero_vector():

    with pytest.raises(ValueError):

        cosine_similarity(
            np.array([0.0, 0.0]),
            np.array([1.0, 2.0])
        )


def test_dimension_mismatch():

    with pytest.raises(ValueError):

        cosine_similarity(
            np.array([1.0, 2.0]),
            np.array([1.0, 2.0, 3.0])
        )


@pytest.fixture
def vector_store(tmp_path):

    store = VectorStore(
        storage_path=str(tmp_path / "qdrant"),
        collection_name="test_collection"
    )

    store.create_collection(dimension=3)

    chunks = [
        {
            "chunk_id": "P01_p1_t0",
            "paper_id": "P01",
            "text": "Document A"
        },
        {
            "chunk_id": "P05_p1_t0",
            "paper_id": "P05",
            "text": "Document B"
        }
    ]

    vectors = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0]
    ], dtype=np.float32)

    store.add_chunks(chunks, vectors)

    yield store

    store.close()


def test_vector_count(vector_store):

    assert vector_store.count() == 2


def test_vector_search(vector_store):

    results = vector_store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=1
    )

    assert results[0]["paper_id"] == "P01"
    assert results[0]["score"] == pytest.approx(1.0)


def test_metadata_filter(vector_store):

    results = vector_store.search(
        np.array([1.0, 0.0, 0.0]),
        top_k=5,
        paper_id="P05"
    )

    assert len(results) == 1
    assert results[0]["paper_id"] == "P05"


def test_missing_paper(vector_store):

    results = vector_store.search(
        np.array([1.0, 0.0, 0.0]),
        paper_id="P99"
    )

    assert results == []
