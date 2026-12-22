from unittest.mock import Mock

import pytest

from app.generation.citations import extract_citation_ids
from app.generation.prompts import (
    build_prompt,
    INSUFFICIENT_EVIDENCE
)
from app.generation.rag_pipeline import RAGPipeline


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


@pytest.fixture
def sample_chunk():

    return {
        "paper_id": "P01",
        "page_number": 1,
        "chunk_id": "P01_p1_t0",
        "source": "P01.pdf",
        "text": "RAG retrieves external evidence.",
        "score": 0.85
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
        "app.generation.rag_pipeline.Retriever",
        lambda: mock_retriever
    )

    monkeypatch.setattr(
        "app.generation.rag_pipeline.LLMClient",
        lambda: mock_llm
    )

    instance = RAGPipeline()

    yield instance

    instance.close()


def test_prompt_contains_evidence(sample_chunk):

    prompt = build_prompt(
        "What is RAG?",
        [sample_chunk]
    )

    assert "What is RAG?" in prompt
    assert "RAG retrieves external evidence." in prompt
    assert "S1" in prompt
    assert "P01" in prompt


def test_valid_grounded_answer(pipeline):

    result = pipeline.ask("What is RAG?")

    assert result["status"] == "answered"
    assert len(result["cited_sources"]) == 1


def test_invalid_citation(pipeline):

    pipeline.llm.generate.return_value["answer"] = (
        "Unsupported statement [S99]."
    )

    result = pipeline.ask("What is RAG?")

    assert result["status"] == "citation_validation_failed"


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

    pipeline.llm.generate.assert_not_called()


def test_empty_question(pipeline):

    with pytest.raises(ValueError):
        pipeline.ask("")


def test_invalid_top_k(pipeline):

    with pytest.raises(ValueError):
        pipeline.ask("What is RAG?", top_k=0)


def test_long_question(pipeline):

    with pytest.raises(ValueError):
        pipeline.ask("x" * 1001)
