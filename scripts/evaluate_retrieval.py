import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import Reranker

from evaluation.metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


def main():

    cases = json.loads(
        Path("evaluation/retrieval_cases.json")
        .read_text(encoding="utf-8")
    )

    methods = {
        "Dense": [],
        "BM25": [],
        "Hybrid": [],
        "Hybrid + Reranking": []
    }

    retriever = HybridRetriever()

    try:

        reranker = Reranker()

        # Warm up both neural models.
        warmup = retriever.dense.retrieve(
            "Research retrieval",
            top_k=2
        )

        reranker.rerank(
            "Research retrieval",
            warmup
        )

        for case in cases:

            query = case["question"]
            relevant = case["relevant_chunks"]

            print(f"\nQuestion: {query}")

            start = perf_counter()

            dense = retriever.dense.retrieve(
                query,
                top_k=20
            )

            dense_time = perf_counter() - start

            start = perf_counter()

            sparse = retriever.sparse.search(
                query,
                top_k=20
            )

            sparse_time = perf_counter() - start

            start = perf_counter()

            hybrid = reciprocal_rank_fusion(
                [dense, sparse],
                k=60
            )

            fusion_time = perf_counter() - start

            hybrid_time = (
                dense_time
                + sparse_time
                + fusion_time
            )

            start = perf_counter()

            reranked = reranker.rerank(
                query,
                hybrid[:20],
                top_k=5
            )

            reranking_time = perf_counter() - start

            results = {
                "Dense": (dense, dense_time),
                "BM25": (sparse, sparse_time),
                "Hybrid": (hybrid, hybrid_time),
                "Hybrid + Reranking": (
                    reranked,
                    hybrid_time + reranking_time
                )
            }

            for name, (chunks, latency) in results.items():

                ids = [
                    chunk["chunk_id"]
                    for chunk in chunks[:5]
                ]

                metrics = {
                    "precision": precision_at_k(
                        ids, relevant
                    ),
                    "recall": recall_at_k(
                        ids, relevant
                    ),
                    "rr": reciprocal_rank(
                        ids, relevant
                    ),
                    "latency_ms": latency * 1000
                }

                methods[name].append(metrics)

                print(
                    f"{name:22} | "
                    f"P@5: {metrics['precision']:.3f} | "
                    f"R@5: {metrics['recall']:.3f} | "
                    f"RR: {metrics['rr']:.3f}"
                )

        print("\n===== FINAL BENCHMARK =====")

        print(
            f"{'Method':24}"
            f"{'P@5':>8}"
            f"{'R@5':>8}"
            f"{'MRR@5':>8}"
            f"{'ms':>12}"
        )

        for name, records in methods.items():

            p = mean(r["precision"] for r in records)
            r = mean(r["recall"] for r in records)
            mrr = mean(r["rr"] for r in records)
            latency = mean(
                r["latency_ms"] for r in records
            )

            print(
                f"{name:24}"
                f"{p:8.3f}"
                f"{r:8.3f}"
                f"{mrr:8.3f}"
                f"{latency:12.2f}"
            )

    finally:

        retriever.close()


if __name__ == "__main__":
    main()
