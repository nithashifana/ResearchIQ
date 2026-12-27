from app.retrieval.sparse_search import SparseSearch
from app.retrieval.fusion import reciprocal_rank_fusion
import os

class RetrievalManager:

    MODES = {"dense", "bm25", "hybrid", "rerank"}

    def __init__(self):

        self.dense = None
        self.sparse = None
        self.reranker = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None,
        mode: str = "bm25"
    ) -> list[dict]:

        if mode not in self.MODES:
            raise ValueError("Invalid retrieval mode")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("Top-K must be positive")

        if mode in {"bm25", "hybrid", "rerank"}:

            if self.sparse is None:
                self.sparse = SparseSearch()

        if mode in {"dense", "hybrid", "rerank"}:

            if self.dense is None:

                cloud_mode = (
                    os.getenv(
                        "RESEARCHIQ_CLOUD", "false"
                    ).lower() == "true"
                )

                if cloud_mode:

                    from app.retrieval.semantic_search import (
                        SemanticSearch
                    )

                    self.dense = SemanticSearch()

                else:

                    from app.retrieval.retriever import Retriever

                    self.dense = Retriever()

        if mode == "bm25":

            results = self.sparse.search(
                query=query,
                top_k=top_k,
                paper_id=paper_id
            )

        elif mode == "dense":

            results = self.dense.retrieve(
                query=query,
                top_k=top_k,
                paper_id=paper_id
            )

        else:

            candidate_k = max(20, top_k)

            dense_results = self.dense.retrieve(
                query=query,
                top_k=candidate_k,
                paper_id=paper_id
            )

            sparse_results = self.sparse.search(
                query=query,
                top_k=candidate_k,
                paper_id=paper_id
            )

            fused = reciprocal_rank_fusion(
                [dense_results, sparse_results]
            )

            if mode == "rerank" and fused:

                if self.reranker is None:

                    from app.retrieval.reranker import Reranker

                    self.reranker = Reranker()

                results = self.reranker.rerank(
                    query,
                    fused[:candidate_k],
                    top_k=top_k
                )

            else:

                results = fused[:top_k]

        for result in results:

            result["score_type"] = {
                "dense": "cosine",
                "bm25": "bm25",
                "hybrid": "rrf",
                "rerank": "cross_encoder"
            }[mode]

        return results

    def close(self):

        if self.dense is not None:

            self.dense.close()
            self.dense = None
