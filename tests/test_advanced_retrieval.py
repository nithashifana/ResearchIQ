import json
from unittest.mock import Mock

import pytest

from app.retrieval.sparse_search import (
    SparseSearch,
    tokenize
)
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.retrieval_manager import RetrievalManager

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


# ==========================================
# BM25 TESTS
# ==========================================

@pytest.fixture
def sparse_search(tmp_path):

    chunks = [
        {
            "chunk_id": "P01_t0",
            "paper_id": "P01",
            "text": "Hybrid retrieval combines keyword and semantic search."
        },
        {
            "chunk_id": "P02_t0",
            "paper_id": "P02",
            "text": "ParetoRAG prioritizes important sentences."
        },
        {
            "chunk_id": "P03_t0",
            "paper_id": "P03",
            "text": "Neural networks learn representations."
        }
    ]

    path = tmp_path / "chunks.json"

    path.write_text(
        json.dumps(chunks),
        encoding="utf-8"
    )

    return SparseSearch(chunks_path=str(path))


def test_stop_word_removal():

    assert tokenize(
        "What is ParetoRAG?"
    ) == ["paretorag"]


def test_sparse_search(sparse_search):

    results = sparse_search.search(
        "ParetoRAG",
        top_k=1
    )

    assert len(results) == 1
    assert results[0]["paper_id"] == "P02"


def test_sparse_no_keyword_match(sparse_search):

    results = sparse_search.search(
        "football"
    )

    assert results == []


def test_sparse_metadata_filter(sparse_search):

    results = sparse_search.search(
        "ParetoRAG",
        paper_id="P01"
    )

    assert results == []


def test_sparse_stop_words_only(sparse_search):

    assert sparse_search.search(
        "What is it?"
    ) == []


# ==========================================
# RECIPROCAL RANK FUSION TESTS
# ==========================================

def test_rrf_combines_duplicates():

    dense = [
        {"chunk_id": "A", "score": 0.8},
        {"chunk_id": "B", "score": 0.7}
    ]

    sparse = [
        {"chunk_id": "B", "score": 10.0},
        {"chunk_id": "C", "score": 8.0}
    ]

    results = reciprocal_rank_fusion(
        [dense, sparse]
    )

    assert len(results) == 3
    assert results[0]["chunk_id"] == "B"


def test_rrf_score():

    dense = [
        {"chunk_id": "A", "score": 0.8}
    ]

    sparse = [
        {"chunk_id": "A", "score": 10.0}
    ]

    results = reciprocal_rank_fusion(
        [dense, sparse],
        k=60
    )

    assert results[0]["score"] == pytest.approx(
        2 / 61
    )


def test_rrf_preserves_original_scores():

    dense = [
        {"chunk_id": "A", "score": 0.8}
    ]

    reciprocal_rank_fusion([dense])

    assert dense[0]["score"] == 0.8


def test_rrf_empty_results():

    assert reciprocal_rank_fusion(
        [[], []]
    ) == []


def test_rrf_invalid_constant():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [[]],
            k=0
        )


# ==========================================
# EVALUATION METRICS TESTS
# ==========================================

def test_precision_at_k():

    retrieved = ["A", "B", "C", "D", "E"]
    relevant = ["A", "C", "F"]

    assert precision_at_k(
        retrieved,
        relevant,
        k=5
    ) == pytest.approx(0.4)


def test_recall_at_k():

    retrieved = ["A", "B", "C", "D", "E"]
    relevant = ["A", "C", "F"]

    assert recall_at_k(
        retrieved,
        relevant,
        k=5
    ) == pytest.approx(2 / 3)


def test_reciprocal_rank():

    assert reciprocal_rank(
        ["A", "B", "C"],
        ["B"],
        k=5
    ) == pytest.approx(0.5)


def test_metrics_no_matches():

    retrieved = ["A", "B", "C"]
    relevant = ["X"]

    assert precision_at_k(
        retrieved, relevant
    ) == 0.0

    assert recall_at_k(
        retrieved, relevant
    ) == 0.0

    assert reciprocal_rank(
        retrieved, relevant
    ) == 0.0


# ==========================================
# RETRIEVAL MANAGER TESTS
# ==========================================

def test_lazy_initialization():

    manager = RetrievalManager()

    assert manager.dense is None
    assert manager.sparse is None
    assert manager.reranker is None


def test_bm25_does_not_load_neural_models(
    monkeypatch
):

    mock_sparse = Mock()

    mock_sparse.search.return_value = [
        {
            "chunk_id": "A",
            "score": 5.0
        }
    ]

    monkeypatch.setattr(
        "app.retrieval.retrieval_manager.SparseSearch",
        lambda: mock_sparse
    )

    manager = RetrievalManager()

    try:

        results = manager.retrieve(
            "ParetoRAG",
            mode="bm25"
        )

        assert results[0]["score_type"] == "bm25"

        assert manager.dense is None
        assert manager.reranker is None

    finally:

        manager.close()


def test_manager_invalid_mode():

    manager = RetrievalManager()

    with pytest.raises(ValueError):

        manager.retrieve(
            "Research question",
            mode="unknown"
        )
