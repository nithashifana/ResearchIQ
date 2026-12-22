from google.genai import errors

from app.generation.rag_pipeline import RAGPipeline


def main():

    pipeline = RAGPipeline()

    try:

        print("\nResearchIQ — AI Research Assistant")
        print("Ask questions about your research papers.")
        print("Type 'exit' to quit.\n")

        while True:

            try:

                query = input(
                    "\nAsk ResearchIQ: "
                ).strip()

                if query.lower() == "exit":
                    break

                if not query:
                    continue

                paper_id = input(
                    "Paper filter (Enter for all): "
                ).strip().upper()

            except (KeyboardInterrupt, EOFError):

                print("\nExiting ResearchIQ.")
                break

            try:

                result = pipeline.ask(
                    query=query,
                    top_k=5,
                    paper_id=paper_id or None
                )

            except ValueError as error:

                print("Invalid input:", error)
                continue

            except errors.APIError as error:

                print(
                    "LLM API request failed. Status:",
                    error.code
                )
                continue

            except RuntimeError:

                print("Unable to generate an answer.")
                continue

            print("\n========== ANSWER ==========\n")

            print(result["answer"])

            print("\n========== CITATIONS ==========")

            for source in result["cited_sources"]:

                print(
                    f"\n[{source['source_id']}] "
                    f"{source['paper_id']} "
                    f"| Page {source['page_number']}"
                )

                print("PDF:", source["source"])
                print("Chunk:", source["chunk_id"])

                print(
                    f"Similarity: {source['score']:.4f}"
                )

                print("Evidence:", source["text"])

            print("\n========== METRICS ==========")

            print("Status:", result["status"])

            print(
                "Retrieved chunks:",
                len(result["sources"])
            )

            print(
                "Cited chunks:",
                len(result["cited_sources"])
            )

            print(
                f"Retrieval latency: "
                f"{result['retrieval_latency']:.4f}s"
            )

            print(
                f"Generation latency: "
                f"{result['generation_latency']:.4f}s"
            )

            print(
                f"Total latency: "
                f"{result['total_latency']:.4f}s"
            )

            print(
                "Total tokens:",
                result["total_tokens"]
            )

    finally:

        pipeline.close()


if __name__ == "__main__":
    main()
