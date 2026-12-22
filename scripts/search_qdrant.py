from time import perf_counter

from app.retrieval.retriever import Retriever


def main():

    retriever = Retriever()

    try:

        print("\nResearchIQ — Qdrant Search")
        print("Type 'exit' to quit.\n")

        while True:

            try:
                query = input(
                    "Ask ResearchIQ: "
                ).strip()

            except (KeyboardInterrupt, EOFError):
                print("\nExiting ResearchIQ.")
                break

            if query.lower() == "exit":
                break

            if not query:
                continue

            paper_id = input(
                "Paper ID filter (Enter for all): "
            ).strip().upper()

            start_time = perf_counter()

            results = retriever.retrieve(
                query=query,
                top_k=5,
                paper_id=paper_id or None
            )

            elapsed = perf_counter() - start_time

            if not results:
                print("No matching documents found.")

            for rank, result in enumerate(
                results, start=1
            ):

                print(f"\nRank: {rank}")
                print("Paper:", result["paper_id"])
                print("Page:", result["page_number"])
                print("Chunk:", result["chunk_id"])
                print(f"Score: {result['score']:.4f}")
                print("Text:", result["text"][:400])
                print("-" * 50)

            print(
                f"\nSearch latency: {elapsed:.4f}s\n"
            )

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
