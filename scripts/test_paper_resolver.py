from time import perf_counter

from app.orchestration.paper_resolver import PaperResolver


def main():

    resolver = PaperResolver()

    cases = [
        ("What is ParetoRAG?", ["P05"]),

        ("Show the architecture of MS-RAG", ["P02"]),

        ("Compare ParetoRAG and MS-RAG", ["P05", "P02"]),

        ("Explain InfoGain-RAG", ["P03"]),

        ("Explain MAIN-RAG", ["P07"]),

        ("Compare P01 and P03", ["P01", "P03"]),

        ("Explain Table 1 of LiveRAG", ["P08"]),

        ("What is hybrid retrieval?", []),

        ("What is question decomposition?", []),

        ("Compare MS-RAG and MS-RAG", ["P02"]),

        ("Explain paretorag", ["P05"]),

        ("Compare P08 and P01", ["P08", "P01"])
    ]

    correct = 0

    start = perf_counter()

    for query, expected in cases:

        predicted = resolver.resolve(query)

        passed = predicted == expected

        correct += int(passed)

        print(f"\nQuery: {query}")
        print("Expected:", expected)
        print("Predicted:", predicted)
        print("Result:", "PASS" if passed else "FAIL")

    elapsed = perf_counter() - start

    print("\n========== PAPER RESOLVER BENCHMARK ==========")

    print("Total queries:", len(cases))
    print("Correct predictions:", correct)
    print(f"Accuracy: {correct / len(cases) * 100:.2f}%")
    print(f"Total latency: {elapsed * 1000:.4f} ms")


if __name__ == "__main__":
    main()
