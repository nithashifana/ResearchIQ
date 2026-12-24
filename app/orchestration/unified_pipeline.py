from app.orchestration.query_router import QueryRouter

from app.orchestration.paper_resolver import (
    PaperResolver,
    PAPER_ALIASES
)
from app.orchestration.guardrails import validate_query
from app.generation.llm import LLMClient
from app.generation.rag_pipeline import RAGPipeline
from app.generation.visual_rag_pipeline import VisualRAGPipeline


class UnifiedPipeline:

    def __init__(self):

        self.router = QueryRouter()
        self.resolver = PaperResolver()
        self.llm = LLMClient()

        self.text_pipeline = None
        self.visual_pipeline = None

    def ask(
        self,
        query: str,
        paper_id: str | None = None,
        mode: str = "bm25"
    ) -> dict:

        query = validate_query(query)

        route = self.router.route(query)

        detected_papers = self.resolver.resolve(query)

        if paper_id:

            paper_id = paper_id.strip().upper()

            if paper_id not in PAPER_ALIASES:
                raise ValueError("Invalid paper ID")

            if detected_papers and any(
                pid != paper_id
                for pid in detected_papers
            ):
                raise ValueError(
                    "Selected paper conflicts with question"
                )

        selected_papers = (
            [paper_id]
            if paper_id
            else detected_papers
        )

        if len(selected_papers) > 3:

            raise ValueError(
                "Compare a maximum of three papers"
            )

        selected_paper = (
            selected_papers[0]
            if selected_papers
            else None
        )

        # Visual workflow

        if route == "visual":

            if len(selected_papers) > 1:

                raise ValueError(
                    "Cross-paper visual comparison is "
                    "not currently supported"
                )

            if self.visual_pipeline is None:

                self.visual_pipeline = VisualRAGPipeline(
                    llm=self.llm
                )

            result = self.visual_pipeline.ask(
                query=query,
                paper_id=selected_paper,
                top_k=2
            )

            executed_route = "visual"

        # Text and comparison workflows

        else:

            if self.text_pipeline is None:

                self.text_pipeline = RAGPipeline(
                    llm=self.llm
                )

            if route == "research_gap":

                if len(selected_papers) > 1:

                    result = self.text_pipeline.ask(
                        query=query,
                        paper_ids=selected_papers,
                        mode=mode,
                        top_k=3,
                        task="research_gap"
                    )

                else:

                    result = self.text_pipeline.ask(
                        query=query,
                        paper_id=selected_paper,
                        mode=mode,
                        top_k=8,
                        task="research_gap"
                    )

                executed_route = "research_gap"

            elif len(selected_papers) > 1:

                result = self.text_pipeline.ask(
                    query=query,
                    paper_ids=selected_papers,
                    mode=mode,
                    top_k=3
                )

                executed_route = "comparison"

            else:

                result = self.text_pipeline.ask(
                    query=query,
                    paper_id=selected_paper,
                    mode=mode,
                    top_k=5
                )

                executed_route = "text"


        result["route"] = route

        result["executed_route"] = executed_route

        result["detected_papers"] = detected_papers

        result["selected_papers"] = selected_papers

        return result

    def close(self):

        try:

            if self.text_pipeline is not None:
                self.text_pipeline.close()

        finally:

            try:

                if self.visual_pipeline is not None:
                    self.visual_pipeline.close()

            finally:

                self.llm.close()
