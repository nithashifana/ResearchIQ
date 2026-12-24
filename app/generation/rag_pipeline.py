from time import perf_counter

from app.retrieval.retrieval_manager import RetrievalManager
from app.generation.llm import LLMClient
from app.generation.citations import extract_citation_ids
from app.orchestration.query_decomposer import (
    build_paper_query,
    build_gap_query
)
from app.generation.prompts import (
    SYSTEM_PROMPT,
    INSUFFICIENT_EVIDENCE,
    COMPARISON_SYSTEM_PROMPT,
    RESEARCH_GAP_SYSTEM_PROMPT,
    build_prompt
)


class RAGPipeline:

    def __init__(self, llm=None):

        self.owns_llm = llm is None
        self.llm = LLMClient() if llm is None else llm

        try:
            self.retriever = RetrievalManager()

        except Exception:
            if self.owns_llm:
                self.llm.close()
            raise

    def ask(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None,
        mode: str = "bm25",
        paper_ids: list[str] | None = None,
        task: str = "text"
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
        if task not in {"text", "research_gap"}:
            raise ValueError("Invalid task")

        if paper_id and paper_ids:
            raise ValueError(
                "Use either paper_id or paper_ids"
            )

        selected_ids = list(dict.fromkeys(
            pid.strip().upper()
            for pid in (paper_ids or [])
        ))

        if len(selected_ids) > 3:
            raise ValueError(
                "Compare a maximum of three papers"
            )

        if selected_ids and top_k * len(selected_ids) > 10:
            raise ValueError(
                "Total evidence budget cannot exceed 10 chunks"
            )

        comparison = len(selected_ids) > 1

        start_time = perf_counter()
        retrieval_start = perf_counter()

        chunks = []
        missing_papers = []

        # Paper-aware retrieval

        if selected_ids:

            for pid in selected_ids:

                retrieval_query = build_paper_query(
                    query=query,
                    paper_id=pid
                )

                if task == "research_gap":
                    retrieval_query = build_gap_query(
                        retrieval_query
                    )

                results = self.retriever.retrieve(
                    query=retrieval_query,
                    top_k=top_k,
                    paper_id=pid,
                    mode=mode
                )

                if not results:
                    missing_papers.append(pid)

                chunks.extend(results)

        else:

            retrieval_query = (
                build_gap_query(query)
                if task == "research_gap"
                else query
            )

            chunks = self.retriever.retrieve(
                query=retrieval_query,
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

        # Abstain if a required paper has no evidence.

        if not chunks or missing_papers:

            return {
                "question": query,
                "answer": INSUFFICIENT_EVIDENCE,
                "status": "insufficient_evidence",
                "retrieval_mode": mode,
                "sources": sources,
                "cited_sources": [],
                "invalid_citations": [],
                "missing_papers": missing_papers,
                "model": None,
                "retrieval_latency": retrieval_latency,
                "generation_latency": 0.0,
                "total_latency": perf_counter() - start_time,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0
            }

        # Select generation instructions.

        if task == "research_gap":
            system_instruction = RESEARCH_GAP_SYSTEM_PROMPT

        elif comparison:
            system_instruction = COMPARISON_SYSTEM_PROMPT

        else:
            system_instruction = SYSTEM_PROMPT


        prompt = build_prompt(query, chunks)

        response = self.llm.generate(
            prompt=prompt,
            system_instruction=system_instruction
        )

        answer = response["answer"]

        valid_ids = {
            source["source_id"]
            for source in sources
        }

        cited_ids = extract_citation_ids(answer)

        invalid_ids = cited_ids - valid_ids

        cited_sources = [
            source
            for source in sources
            if source["source_id"] in cited_ids
        ]

        cited_papers = {
            source["paper_id"]
            for source in cited_sources
        }

        missing_papers = (
            [
                pid for pid in selected_ids
                if pid not in cited_papers
            ]
            if comparison else []
        )

        # Validate citation IDs and paper coverage.

        if answer == INSUFFICIENT_EVIDENCE:

            status = "insufficient_evidence"

            cited_sources = []

        elif invalid_ids or not cited_ids or missing_papers:

            status = "citation_validation_failed"

            answer = (
                "Unable to provide a validated answer "
                "using the retrieved sources."
            )

            cited_sources = []

        else:

            status = "answered"

        return {
            "question": query,
            "answer": answer,
            "status": status,
            "retrieval_mode": mode,
            "sources": sources,
            "cited_sources": cited_sources,
            "invalid_citations": sorted(invalid_ids),
            "missing_papers": missing_papers,
            "model": response["model"],
            "retrieval_latency": retrieval_latency,
            "generation_latency": response[
                "generation_latency"
            ],
            "total_latency": perf_counter() - start_time,
            "input_tokens": response["input_tokens"],
            "output_tokens": response["output_tokens"],
            "total_tokens": response["total_tokens"]
        }

    def close(self):

        try:
            self.retriever.close()

        finally:
            if self.owns_llm:
                self.llm.close()
