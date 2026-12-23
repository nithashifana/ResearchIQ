from unittest.mock import Mock

import pytest

from app.generation.citations import extract_citation_ids
from app.generation.prompts import (
    build_prompt,
    INSUFFICIENT_EVIDENCE
)
from app.generation.rag_pipeline import RAGPipeline


# ==========================================
# CITATION TESTS
# ==========================================

def test_single_citation():

    assert extract_citation_ids(
        "Research finding [S1]."
    ) == {"S1"}


def test_grouped_citations():

    assert extract_citation_ids(
        "Research finding [S1, S2, S3]."
    ) == {"S1", "S2", "S3"}


def test_duplicate_citations():

    assert extract_citation_ids(
        "Finding [S1]. Another finding [S1]."
    ) == {"S1"}


def test_no_citations():

    assert extract_citation_ids(
        "No supporting references."
    ) == set()


# ==========================================
# TEST FIXTURES
# ==========================================

@pytest.fixture
def sample_chunk():

    return {
        "paper_id": "P01",
        "page_number": 1,
        "chunk_id": "P01_p1_t0",
        "source": "P01.pdf",
        "text": "RAG retrieves external evidence.",
        "score": 4.85,
        "score_type": "bm25"
    }


@pytest.fixture
def pipeline(monkeypatch, sample_chunk):

    mock_retriever = Mock()

    mock_retriever.retrieve.return_value = [
        sample_chunk
    ]

    mock_llm = Mock()

    mock_llm.generate.return_value = {
        "answer": "RAG retrieves external evidence [S1].",
        "model": "mock-model",
        "generation_latency": 0.0,
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120
    }

    monkeypatch.setattr(
        "app.generation.rag_pipeline.RetrievalManager",
        Mock(
            return_value=mock_retriever,
            MODES={
                "dense",
                "bm25",
                "hybrid",
                "rerank"
            }
        )
    )

    monkeypatch.setattr(
        "app.generation.rag_pipeline.LLMClient",
        lambda: mock_llm
    )

    instance = RAGPipeline()

    yield instance

    instance.close()


# ==========================================
# PROMPT TESTS
# ==========================================

def test_prompt_contains_evidence(sample_chunk):

    prompt = build_prompt(
        "What is RAG?",
        [sample_chunk]
    )

    assert "What is RAG?" in prompt
    assert "RAG retrieves external evidence." in prompt
    assert "S1" in prompt
    assert "P01" in prompt


# ==========================================
# GENERATION AND CITATION VALIDATION
# ==========================================

def test_valid_grounded_answer(pipeline):

    result = pipeline.ask("What is RAG?")

    assert result["status"] == "answered"
    assert len(result["cited_sources"]) == 1
    assert result["invalid_citations"] == []


def test_invalid_citation(pipeline):

    pipeline.llm.generate.return_value["answer"] = (
        "Unsupported statement [S99]."
    )

    result = pipeline.ask("What is RAG?")

    assert result["status"] == "citation_validation_failed"
    assert "S99" in result["invalid_citations"]


def test_invalid_grouped_citation(pipeline):

    pipeline.llm.generate.return_value["answer"] = (
        "Unsupported statement [S1, S99]."
    )

    result = pipeline.ask("What is RAG?")

    assert result["status"] == "citation_validation_failed"
    assert "S99" in result["invalid_citations"]


def test_answer_without_citation(pipeline):

    pipeline.llm.generate.return_value["answer"] = (
        "An unsupported answer."
    )

    result = pipeline.ask("What is RAG?")

    assert result["status"] == "citation_validation_failed"


# ==========================================
# INSUFFICIENT EVIDENCE TESTS
# ==========================================

def test_insufficient_evidence(pipeline):

    pipeline.llm.generate.return_value["answer"] = (
        INSUFFICIENT_EVIDENCE
    )

    result = pipeline.ask("Unanswerable question")

    assert result["status"] == "insufficient_evidence"


def test_no_retrieved_chunks(pipeline):

    pipeline.retriever.retrieve.return_value = []

    result = pipeline.ask("Unanswerable question")

    assert result["status"] == "insufficient_evidence"
    assert result["total_tokens"] == 0
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["generation_latency"] == 0.0
    assert result["sources"] == []
    assert result["cited_sources"] == []

    pipeline.llm.generate.assert_not_called()


# ==========================================
# INPUT VALIDATION TESTS
# ==========================================

def test_empty_question(pipeline):

    with pytest.raises(ValueError):
        pipeline.ask("")


def test_invalid_top_k(pipeline):

    with pytest.raises(ValueError):
        pipeline.ask("What is RAG?", top_k=0)


def test_long_question(pipeline):

    with pytest.raises(ValueError):
        pipeline.ask("x" * 1001)


def test_invalid_retrieval_mode(pipeline):

    with pytest.raises(
        ValueError,
        match="Invalid retrieval mode"
    ):
        pipeline.ask(
            "What is RAG?",
            mode="unknown"
        )

    pipeline.retriever.retrieve.assert_not_called()
    pipeline.llm.generate.assert_not_called()


# ==========================================
# RETRIEVAL MODE TESTS
# ==========================================

@pytest.mark.parametrize(
    "mode, score_type",
    [
        ("bm25", "bm25"),
        ("dense", "cosine"),
        ("hybrid", "rrf"),
        ("rerank", "cross_encoder")
    ]
)
def test_retrieval_modes(
    pipeline,
    sample_chunk,
    mode,
    score_type
):

    sample_chunk["score_type"] = score_type

    result = pipeline.ask(
        query="What is RAG?",
        top_k=5,
        paper_id="P01",
        mode=mode
    )

    assert result["status"] == "answered"
    assert result["retrieval_mode"] == mode

    assert (
        result["cited_sources"][0]["score_type"]
        == score_type
    )

    pipeline.retriever.retrieve.assert_called_once_with(
        query="What is RAG?",
        top_k=5,
        paper_id="P01",
        mode=mode
    )


def test_default_retrieval_mode(pipeline):

    result = pipeline.ask("What is RAG?")

    assert result["retrieval_mode"] == "bm25"

    pipeline.retriever.retrieve.assert_called_once_with(
        query="What is RAG?",
        top_k=5,
        paper_id=None,
        mode="bm25"
    )


# ==========================================
# RESPONSE CONSISTENCY TEST
# ==========================================

def test_response_schema_consistency(pipeline):

    answered = pipeline.ask("What is RAG?")

    pipeline.retriever.retrieve.return_value = []

    unanswered = pipeline.ask("Unanswerable question")

    assert set(answered.keys()) == set(unanswered.keys())
