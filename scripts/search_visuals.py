from time import perf_counter

from app.retrieval.visual_retriever import (
    VisualRetriever
)


def main():

    start = perf_counter()

    retriever = VisualRetriever()

    initialization_time = (
        perf_counter() - start
    )

    print("\nResearchIQ — Visual Search")

    print(
        "Indexed visual records:",
        len(retriever.records)
    )

    print(
        f"Initialization: "
        f"{initialization_time * 1000:.2f} ms"
    )

    print("Type 'exit' to quit.")

    try:

        while True:

            query = input(
                "\nVisual query: "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            paper_id = input(
                "Paper filter (Enter for all): "
            ).strip().upper()

            start = perf_counter()

            results = retriever.retrieve(
                query=query,
                top_k=3,
                paper_id=paper_id or None
            )

            elapsed = (
                perf_counter() - start
            )

            if not results:

                print(
                    "\nNo matching visual evidence."
                )

            for rank, result in enumerate(
                results,
                start=1
            ):

                print(
                    f"\n========== RANK {rank} =========="
                )

                print(
                    "Visual ID:",
                    result["visual_id"]
                )

                print(
                    "Paper:",
                    result["paper_id"]
                )

                print(
                    "Page:",
                    result["page_number"]
                )

                print(
                    "Visual:",
                    result["visual_type"],
                    result["visual_number"]
                )

                print(
                    "Extraction:",
                    result["extraction_method"]
                )

                print(
                    f"BM25 score: "
                    f"{result['score']:.4f}"
                )

                print(
                    "Caption:",
                    result["caption"]
                )

                print(
                    "Image:",
                    result["image_path"]
                )

            print("\n========== METRICS ==========")

            print(
                "Retrieved visuals:",
                len(results)
            )

            print(
                f"Retrieval latency: "
                f"{elapsed * 1000:.2f} ms"
            )

    except (KeyboardInterrupt, EOFError):

        print("\nExiting visual search.")


if __name__ == "__main__":
    main()
