from time import perf_counter

from app.retrieval.semantic_search import SemanticSearch


def main():

    search_engine = SemanticSearch()

    print("\nResearchIQ Semantic Search")
    print("Type 'exit' to quit.\n")

    while True:

        try:
            query = input("Ask ResearchIQ: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting ResearchIQ.")
            break

        if query.lower() == "exit":
            break

        if not query:
            continue

        start_time = perf_counter()

        results = search_engine.search(
            query,
            top_k=5
        )

        elapsed_time = perf_counter() - start_time

        print("\n----- Retrieved Evidence -----")

        for rank, result in enumerate(
            results, start=1
        ):

            print(f"\nRank: {rank}")
            print("Paper:", result["paper_id"])
            print("Page:", result["page_number"])
            print("Chunk:", result["chunk_id"])
            print(f"Score: {result['score']:.4f}")
            print("Text:", result["text"][:500])
            print("-" * 50)

        print(
            f"\nSearch latency: {elapsed_time:.4f}s\n"
        )


if __name__ == "__main__":
    main()
