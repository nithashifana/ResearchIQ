from app.retrieval.retriever import Retriever
from app.retrieval.sparse_search import SparseSearch
from app.retrieval.fusion import reciprocal_rank_fusion


class HybridRetriever:
    """Combine dense and BM25 retrieval."""

    def __init__(
        self,
        candidate_k: int = 20,
        rrf_k: int = 60
    ):

        if candidate_k <= 0 or rrf_k <= 0:
            raise ValueError("Invalid retrieval configuration")

        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        self.sparse = SparseSearch()
        self.dense = Retriever()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: str | None = None
    ) -> list[dict]:

        if not query.strip():
            raise ValueError("Query cannot be empty")

        if top_k <= 0:
            raise ValueError("Top-K must be positive")

        candidate_k = max(
            self.candidate_k,
            top_k
        )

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

        fused_results = reciprocal_rank_fusion(
            [dense_results, sparse_results],
            k=self.rrf_k
        )

        return fused_results[:top_k]

    def close(self) -> None:

        self.dense.close()
