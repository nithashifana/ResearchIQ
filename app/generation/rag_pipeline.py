from time import perf_counter

from app.retrieval.retrieval_manager import RetrievalManager
from app.generation.llm import LLMClient
from app.generation.citations import extract_citation_ids
from app.generation.prompts import (
    SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE,
    build_prompt
)


class RAGPipeline:
    """Evidence-grounded research question answering."""

    def __init__(self):

        self.llm = LLMClient()

        try:
            self.retriever = RetrievalManager()

        except Exception:
            self.llm.close()
            raise

    def ask(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None,
        mode: str = "bm25"
    ) -> dict:

        query = query.strip()

        if not query:
            raise ValueError("Question cannot be empty")

        if len(query) > 1000:
            raise ValueError("Question is too long")

        if not 1 <= top_k <= 10:
            raise ValueError("Top-K must be between 1 and 10")

        if mode not in RetrievalManager.MODES:
            raise ValueError("Invalid retrieval mode")

        start_time = perf_counter()

        # 1. RETRIEVAL

        retrieval_start = perf_counter()

        chunks = self.retriever.retrieve(
            query=query,
            top_k=top_k,
            paper_id=paper_id,
            mode=mode
        )

        retrieval_latency = (
            perf_counter() - retrieval_start
        )

        sources = []

        for index, chunk in enumerate(chunks, start=1):

            sources.append({
                "source_id": f"S{index}",
                "paper_id": chunk["paper_id"],
                "page_number": chunk["page_number"],
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "score": chunk["score"],
                "score_type": chunk.get(
                    "score_type", "cosine"
                ),
                "text": chunk["text"]
            })

        # Handle empty retrieval results.
        # No LLM API call is required.

        if not chunks:

            return {
                "question": query,
                "answer": INSUFFICIENT_EVIDENCE,
                "status": "insufficient_evidence",
                "retrieval_mode": mode,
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

        # 2. AUGMENTATION

        prompt = build_prompt(query, chunks)

        # 3. GENERATION

        response = self.llm.generate(
            prompt=prompt,
            system_instruction=SYSTEM_PROMPT
        )

        answer = response["answer"]

        # 4. CITATION VALIDATION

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
                "using the retrieved sources."
            )

            cited_ids = set()

        else:

            status = "answered"

        cited_sources = [
            source for source in sources
            if source["source_id"] in cited_ids
        ]

        # 5. RETURN STRUCTURED RESPONSE

        return {
            "question": query,
            "answer": answer,
            "status": status,
            "retrieval_mode": mode,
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

        try:
            self.retriever.close()

        finally:
            self.llm.close()
