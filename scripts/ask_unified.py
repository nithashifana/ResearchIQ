from google.genai import errors

from app.orchestration.unified_pipeline import (
    UnifiedPipeline
)


def main():

    pipeline = UnifiedPipeline()

    print("\nResearchIQ — Unified Research Assistant")
    print("Automatic text and visual question answering.")
    print("Type 'exit' to quit.")

    try:

        while True:

            query = input(
                "\nAsk ResearchIQ: "
            ).strip()

            if query.lower() == "exit":
                break

            if not query:
                continue

            try:

                result = pipeline.ask(query)

            except ValueError as error:

                print("Invalid request:", error)
                continue

            except errors.APIError as error:

                print("Gemini API error:", error.code)
                continue

            except (RuntimeError, OSError) as error:

                print("Processing error:", error)
                continue

            print("\n========== ROUTING ==========")

            print("Detected route:", result["route"])

            print(
                "Executed route:",
                result["executed_route"]
            )

            print(
                "Detected papers:",
                result["detected_papers"] or "None"
            )

            print(
                "Selected papers:",
                result["selected_papers"] or "All"
            )

            print("\n========== ANSWER ==========\n")

            print(result["answer"])

            print("\n========== SOURCES ==========")

            for source in result["cited_sources"]:

                print(
                    f"\n[{source['source_id']}] "
                    f"{source['paper_id']} "
                    f"| Page {source['page_number']}"
                )

                if "visual_id" in source:

                    print("Visual:", source["visual_id"])
                    print("Caption:", source["caption"])
                    print("Image:", source["image_path"])

                else:

                    print("Chunk:", source["chunk_id"])
                    print("Evidence:", source["text"])

            print("\n========== METRICS ==========")

            print("Status:", result["status"])
            print("Retrieval mode:", result["retrieval_mode"])
            print("Retrieved sources:", len(result["sources"]))
            print("Cited sources:", len(result["cited_sources"]))
            print("Total tokens:", result["total_tokens"])

            print(
                f"Total latency: "
                f"{result['total_latency']:.4f}s"
            )

    except (KeyboardInterrupt, EOFError):

        print("\nExiting ResearchIQ.")

    finally:

        pipeline.close()


if __name__ == "__main__":
    main()
