from time import perf_counter

from app.retrieval.visual_retriever import VisualRetriever
from app.generation.llm import LLMClient
from app.generation.citations import extract_citation_ids
from app.generation.prompts import INSUFFICIENT_EVIDENCE
from app.generation.visual_prompts import (
    VISUAL_SYSTEM_PROMPT,
    build_visual_prompt
)


class VisualRAGPipeline:
    """Evidence-grounded visual question answering."""

    def __init__(self, llm=None):

        self.retriever = VisualRetriever()

        self.owns_llm = llm is None

        self.llm = (
            LLMClient()
            if llm is None
            else llm
        )

    def ask(
        self,
        query: str,
        top_k: int = 2,
        paper_id: str | None = None,
        visual_type: str | None = None
    ) -> dict:

        query = query.strip()

        # 1. INPUT VALIDATION

        if not query:
            raise ValueError(
                "Question cannot be empty"
            )

        if len(query) > 1000:
            raise ValueError(
                "Question is too long"
            )

        if not 1 <= top_k <= 3:
            raise ValueError(
                "Visual Top-K must be between 1 and 3"
            )

        start_time = perf_counter()

        # 2. VISUAL RETRIEVAL

        retrieval_start = perf_counter()

        visuals = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            paper_id=paper_id,
            visual_type=visual_type
        )

        retrieval_latency = (
            perf_counter() - retrieval_start
        )

        sources = []

        for index, visual in enumerate(
            visuals,
            start=1
        ):

            sources.append({
                "source_id": f"V{index}",
                "visual_id": visual["visual_id"],
                "paper_id": visual["paper_id"],
                "page_number": visual["page_number"],
                "source": visual["source"],
                "visual_type": visual["visual_type"],
                "visual_number": visual["visual_number"],
                "caption": visual["caption"],
                "image_path": visual["image_path"],
                "bbox": visual.get("bbox"),
                "extraction_method": (
                    visual["extraction_method"]
                ),
                "nearby_text": visual.get(
                    "nearby_text", ""
                ),
                "score": visual["score"],
                "score_type": visual["score_type"]
            })

        # 3. HANDLE MISSING EVIDENCE

        if not visuals:

            return {
                "question": query,
                "answer": INSUFFICIENT_EVIDENCE,
                "status": "insufficient_evidence",
                "retrieval_mode": "visual",
                "sources": [],
                "cited_sources": [],
                "invalid_citations": [],
                "model": None,
                "retrieval_latency": retrieval_latency,
                "generation_latency": 0.0,
                "total_latency": (
                    perf_counter() - start_time
                ),
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }

        # 4. PROMPT CONSTRUCTION

        prompt = build_visual_prompt(
            query=query,
            visuals=visuals
        )

        image_paths = [
            visual["image_path"]
            for visual in visuals
        ]

        # 5. MULTIMODAL GENERATION

        response = self.llm.generate(
            prompt=prompt,
            system_instruction=VISUAL_SYSTEM_PROMPT,
            image_paths=image_paths
        )

        answer = response["answer"]

        # 6. VISUAL CITATION VALIDATION

        valid_ids = {
            source["source_id"]
            for source in sources
        }

        cited_ids = extract_citation_ids(answer)

        invalid_ids = cited_ids - valid_ids

        if answer == INSUFFICIENT_EVIDENCE:

            status = "insufficient_evidence"

        elif invalid_ids or not cited_ids:

            status = "citation_validation_failed"

            answer = (
                "Unable to provide a validated answer "
                "using the retrieved visual sources."
            )

            cited_ids = set()

        else:

            status = "answered"

        cited_sources = [
            source for source in sources
            if source["source_id"] in cited_ids
        ]

        # 7. STRUCTURED RESPONSE

        return {
            "question": query,
            "answer": answer,
            "status": status,
            "retrieval_mode": "visual",
            "sources": sources,
            "cited_sources": cited_sources,
            "invalid_citations": sorted(invalid_ids),
            "model": response["model"],
            "retrieval_latency": retrieval_latency,
            "generation_latency": (
                response["generation_latency"]
            ),
            "total_latency": (
                perf_counter() - start_time
            ),
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }

    def close(self) -> None:

        if self.owns_llm:
            self.llm.close()
