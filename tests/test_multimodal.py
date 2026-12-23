from unittest.mock import Mock

import pytest

from app.generation.citations import extract_citation_ids
from app.generation.prompts import INSUFFICIENT_EVIDENCE
from app.generation.visual_prompts import build_visual_prompt
from app.generation.visual_rag_pipeline import VisualRAGPipeline


@pytest.fixture
def sample_visual():

    return {
        "visual_id": "P01_p1_figure_1",
        "paper_id": "P01",
        "page_number": 1,
        "source": "P01.pdf",
        "visual_type": "figure",
        "visual_number": "1",
        "caption": "Question decomposition architecture",
        "image_path": "data/visuals/test.png",
        "bbox": [10, 20, 300, 400],
        "extraction_method": "figure_crop",
        "nearby_text": "Question decomposition improves coverage.",
        "table_rows": [],
        "score": 5.2,
        "score_type": "weighted_visual_bm25"
    }


@pytest.fixture
def pipeline(monkeypatch, sample_visual):

    mock_retriever = Mock()

    mock_retriever.retrieve.return_value = [
        sample_visual
    ]

    mock_llm = Mock()

    mock_llm.generate.return_value = {
        "answer": "The architecture decomposes queries [V1].",
        "model": "mock-model",
        "generation_latency": 0.01,
        "input_tokens": 100,
        "output_tokens": 20,
        "total_tokens": 120
    }

    monkeypatch.setattr(
        "app.generation.visual_rag_pipeline.VisualRetriever",
        lambda: mock_retriever
    )

    monkeypatch.setattr(
        "app.generation.visual_rag_pipeline.LLMClient",
        lambda: mock_llm
    )

    rag = VisualRAGPipeline()

    yield rag

    rag.close()


# 1. Visual citation extraction

def test_visual_citation():

    assert extract_citation_ids(
        "Architecture [V1]"
    ) == {"V1"}


# 2. Mixed citation extraction

def test_mixed_citations():

    assert extract_citation_ids(
        "Evidence [S1, V1] and [V2]"
    ) == {"S1", "V1", "V2"}


# 3. Visual prompt construction

def test_visual_prompt(sample_visual):

    prompt = build_visual_prompt(
        "Explain Figure 1",
        [sample_visual]
    )

    assert "V1" in prompt
    assert "P01" in prompt
    assert sample_visual["caption"] in prompt
    assert sample_visual["nearby_text"] in prompt


# 4. Successful visual answer

def test_visual_answer(pipeline):

    result = pipeline.ask(
        "Explain Figure 1",
        paper_id="P01"
    )

    assert result["status"] == "answered"
    assert result["retrieval_mode"] == "visual"
    assert len(result["cited_sources"]) == 1
    assert result["cited_sources"][0]["source_id"] == "V1"


# 5. Image forwarding

def test_image_forwarding(pipeline, sample_visual):

    pipeline.ask("Explain Figure 1")

    arguments = pipeline.llm.generate.call_args.kwargs

    assert arguments["image_paths"] == [
        sample_visual["image_path"]
    ]


# 6. Paper filter forwarding

def test_visual_paper_filter(pipeline):

    pipeline.ask(
        "Explain Figure 1",
        paper_id="P01"
    )

    pipeline.retriever.retrieve.assert_called_once_with(
        query="Explain Figure 1",
        top_k=2,
        paper_id="P01",
        visual_type=None
    )


# 7. Missing visual evidence

def test_missing_visual(pipeline):

    pipeline.retriever.retrieve.return_value = []

    result = pipeline.ask("Explain Figure 99")

    assert result["status"] == "insufficient_evidence"
    assert result["answer"] == INSUFFICIENT_EVIDENCE
    assert result["total_tokens"] == 0

    pipeline.llm.generate.assert_not_called()


# 8. Invalid visual citation

def test_invalid_visual_citation(pipeline):

    pipeline.llm.generate.return_value[
        "answer"
    ] = "Unsupported finding [V99]"

    result = pipeline.ask("Explain Figure 1")

    assert result["status"] == "citation_validation_failed"
    assert result["invalid_citations"] == ["V99"]
    assert result["cited_sources"] == []


# 9. Missing citation

def test_missing_visual_citation(pipeline):

    pipeline.llm.generate.return_value[
        "answer"
    ] = "An answer without citations."

    result = pipeline.ask("Explain Figure 1")

    assert result["status"] == "citation_validation_failed"


# 10. Model abstention

def test_visual_abstention(pipeline):

    pipeline.llm.generate.return_value[
        "answer"
    ] = INSUFFICIENT_EVIDENCE

    result = pipeline.ask("Explain unknown information")

    assert result["status"] == "insufficient_evidence"
    assert result["cited_sources"] == []


# 11. Empty question

def test_empty_visual_question(pipeline):

    with pytest.raises(ValueError):

        pipeline.ask("   ")


# 12. Excessive image count

def test_invalid_visual_top_k(pipeline):

    with pytest.raises(ValueError):

        pipeline.ask(
            "Explain figures",
            top_k=10
        )


# 13. Question length validation

def test_long_visual_question(pipeline):

    with pytest.raises(ValueError):

        pipeline.ask("a" * 1001)


# 14. Shared client ownership

def test_shared_client_ownership(monkeypatch):

    monkeypatch.setattr(
        "app.generation.visual_rag_pipeline.VisualRetriever",
        lambda: Mock()
    )

    shared_llm = Mock()

    rag = VisualRAGPipeline(
        llm=shared_llm
    )

    rag.close()

    shared_llm.close.assert_not_called()
