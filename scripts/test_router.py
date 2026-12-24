from time import perf_counter

from app.orchestration.query_router import QueryRouter


def main():

    router = QueryRouter()

    test_cases = [
        ("What is ParetoRAG?", "text"),

        ("How does hybrid retrieval work?", "text"),

        ("Explain Figure 2 of ParetoRAG", "visual"),

        ("Show the architecture of MS-RAG", "visual"),

        ("Explain the results in Table 1", "visual"),

        ("Compare ParetoRAG and MS-RAG", "comparison"),

        ("What are the differences between dense and sparse retrieval?",
         "comparison"),

        ("Identify research gaps in advanced RAG",
         "research_gap"),

        ("Suggest future research directions",
         "research_gap"),

        ("Compare the two workflows in Figure 2",
         "visual")
    ]

    correct = 0
    start = perf_counter()

    for query, expected in test_cases:

        predicted = router.route(query)

        passed = predicted == expected

        correct += int(passed)

        print(f"\nQuery: {query}")
        print(f"Expected: {expected}")
        print(f"Predicted: {predicted}")
        print("Result:", "PASS" if passed else "FAIL")

    elapsed = perf_counter() - start

    print("\n========== ROUTER BENCHMARK ==========")

    print("Total queries:", len(test_cases))
    print("Correct routes:", correct)

    print(
        f"Accuracy: "
        f"{correct / len(test_cases) * 100:.2f}%"
    )

    print(f"Total latency: {elapsed * 1000:.4f} ms")


if __name__ == "__main__":
    main()
