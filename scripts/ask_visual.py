from google.genai import errors

from app.generation.visual_rag_pipeline import (
    VisualRAGPipeline
)


def main():

    pipeline = VisualRAGPipeline()

    try:

        print("\nResearchIQ — Visual Research Assistant")
        print("Ask questions about figures and tables.")
        print("Type 'exit' to quit.")

        while True:

            query = input(
                "\nVisual question: "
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
                    top_k=2,
                    paper_id=paper_id or None
                )

            except ValueError as error:

                print("Invalid input:", error)
                continue

            except errors.APIError as error:

                print(
                    "Gemini API request failed:",
                    error.code
                )
                continue

            except (RuntimeError, OSError) as error:

                print(
                    "Unable to analyze visual evidence:",
                    error
                )
                continue

            print("\n========== VISUAL ANSWER ==========\n")

            print(result["answer"])

            print("\n========== VISUAL CITATIONS ==========")

            if not result["cited_sources"]:

                print("No cited visual sources.")

            for source in result["cited_sources"]:

                print(
                    f"\n[{source['source_id']}] "
                    f"{source['paper_id']} "
                    f"| Page {source['page_number']}"
                )

                print(
                    "Visual:",
                    source["visual_type"],
                    source["visual_number"]
                )

                print(
                    "Visual ID:",
                    source["visual_id"]
                )

                print("PDF:", source["source"])

                print("Caption:", source["caption"])

                print("Image:", source["image_path"])

                print(
                    "Extraction method:",
                    source["extraction_method"]
                )

                print(
                    f"{source['score_type']}: "
                    f"{source['score']:.4f}"
                )

            print("\n========== METRICS ==========")

            print("Status:", result["status"])

            print(
                "Retrieval mode:",
                result["retrieval_mode"]
            )

            print(
                "Retrieved visuals:",
                len(result["sources"])
            )

            print(
                "Cited visuals:",
                len(result["cited_sources"])
            )

            print(
                "Model:",
                result["model"] or "Not called"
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

            print("Input tokens:", result["input_tokens"])

            print(
                "Output tokens:",
                result["output_tokens"]
            )

            print("Total tokens:", result["total_tokens"])

    except (KeyboardInterrupt, EOFError):

        print("\nExiting visual assistant.")

    finally:

        pipeline.close()


if __name__ == "__main__":
    main()
