import json
from time import perf_counter

from app.retrieval.retrieval_manager import RetrievalManager


def main():

    with open(
        "evaluation/retrieval_cases.json",
        encoding="utf-8"
    ) as file:

        cases = json.load(file)

    retriever = RetrievalManager()

    try:

        for case in cases:

            query = case["question"]

            print("\n" + "=" * 70)
            print("QUESTION:", query)

            for mode in ["dense", "bm25"]:

                start = perf_counter()

                results = retriever.retrieve(
                    query=query,
                    top_k=5,
                    mode=mode
                )

                elapsed = perf_counter() - start

                print(f"\nMODE: {mode}")
                print(f"Latency: {elapsed * 1000:.2f} ms")

                for rank, chunk in enumerate(
                    results, start=1
                ):

                    print(f"\nRank: {rank}")
                    print("Chunk:", chunk["chunk_id"])
                    print("Paper:", chunk["paper_id"])
                    print("Score:", chunk["score"])
                    print("Evidence:", chunk["text"][:600])

    finally:

        retriever.close()


if __name__ == "__main__":
    main()
