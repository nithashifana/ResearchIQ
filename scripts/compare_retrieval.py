from time import perf_counter
from app.retrieval.reranker import Reranker
from app.retrieval.hybrid_search import HybridRetriever
from app.retrieval.fusion import reciprocal_rank_fusion


def display_results(name, results, elapsed):

    print(f"\n----- {name} -----")

    for rank, result in enumerate(results, start=1):

        print(
            f"\n{rank}. {result['chunk_id']} | "
            f"Score: {result['score']:.6f}"
        )

        print(
            "Text:",
            " ".join(result["text"].split())[:250]
        )

    print(f"\nLatency: {elapsed * 1000:.2f} ms")


def main():

    retriever = HybridRetriever()
    reranker = Reranker()

    try:

        # Warm up the embedding model.
        retriever.dense.retrieve(
            "Research retrieval",
            top_k=1
        )
        warmup_candidates = retriever.dense.retrieve(
            "Research retrieval",
            top_k=2
        )

        reranker.rerank(
            "Research retrieval",
            warmup_candidates,
            top_k=1
        )
        while True:

            query = input(
                "\nResearch question: "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            start = perf_counter()

            dense_results = retriever.dense.retrieve(
                query,
                top_k=20
            )

            dense_time = perf_counter() - start

            start = perf_counter()

            sparse_results = retriever.sparse.search(
                query,
                top_k=20
            )

            sparse_time = perf_counter() - start

            start = perf_counter()

            hybrid_results = reciprocal_rank_fusion(
                [dense_results, sparse_results],
                k=60
            )

            fusion_time = perf_counter() - start
            start = perf_counter()
            reranked_results = reranker.rerank(
                query=query,
                candidates=hybrid_results[:20],
                top_k=5
            )
            reranking_time = perf_counter() - start

            display_results(
                "Dense retrieval",
                dense_results[:5],
                dense_time
            )

            display_results(
                "BM25 retrieval",
                sparse_results[:5],
                sparse_time
            )

            display_results(
                "Hybrid retrieval",
                hybrid_results[:5],
                dense_time + sparse_time + fusion_time
            )
            display_results(
                "Hybrid + Cross-Encoder",
                reranked_results,
                dense_time
                + sparse_time
                + fusion_time
                + reranking_time
            )

            print(
                "\nReranking overhead:",
                f"{reranking_time * 1000:.2f} ms"
            )

            print(
                "\nFusion overhead:",
                f"{fusion_time * 1000:.3f} ms"
            )

            print(
                "Unique candidates:",
                len(hybrid_results)
            )

            print(
                "Dense candidate papers:",
                sorted({
                    r["paper_id"]
                    for r in dense_results
                })
            )

            print(
                "BM25 candidate papers:",
                sorted({
                    r["paper_id"]
                    for r in sparse_results
                })
            )

    except (KeyboardInterrupt, EOFError):

        print("\nExiting ResearchIQ.")

    finally:

        retriever.close()


if __name__ == "__main__":
   
    main()
