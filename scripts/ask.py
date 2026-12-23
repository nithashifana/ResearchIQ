from google.genai import errors

from app.generation.rag_pipeline import RAGPipeline


def main():

    pipeline = RAGPipeline()

    try:

        print("\nResearchIQ — AI Research Assistant")
        print("Ask questions about your research papers.")
        print("Type 'exit' to quit.\n")

        # Select retrieval mode

        mode_map = {
            "1": "bm25",
            "2": "dense",
            "3": "hybrid",
            "4": "rerank"
        }

        print("========== RETRIEVAL MODES ==========")
        print("1. BM25 (Default)")
        print("2. Dense Retrieval")
        print("3. Hybrid Retrieval")
        print("4. Hybrid + Cross-Encoder Reranking")

        while True:

            choice = input(
                "\nSelect retrieval mode [1]: "
            ).strip()

            if choice.lower() == "exit":
                return

            choice = choice or "1"

            if choice in mode_map:

                mode = mode_map[choice]
                break

            print("Invalid choice. Select 1, 2, 3 or 4.")

        print(f"\nSelected retrieval mode: {mode}")

        # Question answering loop

        while True:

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

            try:

                result = pipeline.ask(
                    query=query,
                    top_k=5,
                    paper_id=paper_id or None,
                    mode=mode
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

                print("Unable to process the request.")
                continue

            # Display answer

            print("\n========== ANSWER ==========\n")

            print(result["answer"])

            # Display citations

            print("\n========== CITATIONS ==========")

            if not result["cited_sources"]:

                print("No cited sources.")

            for source in result["cited_sources"]:

                print(
                    f"\n[{source['source_id']}] "
                    f"{source['paper_id']} "
                    f"| Page {source['page_number']}"
                )

                print("PDF:", source["source"])
                print("Chunk:", source["chunk_id"])

                print(
                    f"{source['score_type']} score: "
                    f"{source['score']:.4f}"
                )

                print("Evidence:", source["text"])

            # Display performance metrics

            print("\n========== METRICS ==========")

            print("Status:", result["status"])

            print(
                "Retrieval mode:",
                result["retrieval_mode"]
            )

            print(
                "Model:",
                result["model"] or "Not called"
            )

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
                "Input tokens:",
                result["input_tokens"]
            )

            print(
                "Output tokens:",
                result["output_tokens"]
            )

            print(
                "Total tokens:",
                result["total_tokens"]
            )

    except (KeyboardInterrupt, EOFError):

        print("\nExiting ResearchIQ.")

    finally:

        pipeline.close()


if __name__ == "__main__":
    main()
