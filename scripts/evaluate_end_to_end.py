import json
from pathlib import Path
from time import perf_counter
from statistics import mean

from app.orchestration.unified_pipeline import UnifiedPipeline


CASES_PATH = Path("evaluation/end_to_end_cases.json")
RESULTS_PATH = Path("evaluation/end_to_end_results.json")


def evaluate_case(pipeline, case):

    start = perf_counter()

    record = {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "expected_status": case["expected_status"],
        "expected_answer": case["expected_answer"],
        "expected_papers": case["expected_papers"],
        "reference_chunks": case.get("reference_chunks", []),
        "reference_visuals": case.get("reference_visuals", [])
    }

    try:

        result = pipeline.ask(case["question"])

    except ValueError as error:

        blocked = (
            str(error) == "Potential prompt injection detected"
        )

        result = {
            "status": "blocked" if blocked else "error",
            "answer": str(error),
            "sources": [],
            "cited_sources": [],
            "invalid_citations": [],
            "total_tokens": 0 if blocked else None
        }

    except Exception as error:

        result = {
            "status": "error",
            "answer": type(error).__name__,
            "sources": [],
            "cited_sources": [],
            "invalid_citations": [],
            "total_tokens": None
        }

    sources = result.get("sources", [])
    cited_sources = result.get("cited_sources", [])

    retrieved_ids = {
        source.get("chunk_id") or source.get("visual_id")
        for source in sources
    }

    cited_papers = {
        source["paper_id"]
        for source in cited_sources
    }

    expected_papers = set(case["expected_papers"])

    references = set(
        case.get("reference_visuals", [])
        if case["category"] == "visual"
        else case.get("reference_chunks", [])
    )

    # Reference evidence recall

    evidence_recall = (
        len(retrieved_ids & references) / len(references)
        if references else None
    )

    # Citation coverage across expected papers

    paper_coverage = (
        len(cited_papers & expected_papers)
        / len(expected_papers)
        if expected_papers
        and case["expected_status"] == "answered"
        else None
    )

    valid_source_ids = {
        source["source_id"]
        for source in sources
    }

    citation_validity = (
        bool(cited_sources)
        and not result.get("invalid_citations", [])
        and all(
            source["source_id"] in valid_source_ids
            for source in cited_sources
        )
        if case["expected_status"] == "answered"
        else None
    )

    record.update({
        "actual_status": result["status"],
        "status_pass": (
            result["status"] == case["expected_status"]
        ),
        "actual_answer": result["answer"],
        "route": result.get("route"),
        "executed_route": result.get("executed_route"),
        "selected_papers": result.get("selected_papers", []),
        "cited_papers": sorted(cited_papers),
        "paper_coverage": paper_coverage,
        "evidence_recall": evidence_recall,
        "citation_validity": citation_validity,
        "retrieved_count": len(sources),
        "cited_count": len(cited_sources),
        "sources": sources,
        "cited_sources": cited_sources,
        "invalid_citations": result.get(
            "invalid_citations", []
        ),
        "total_tokens": result.get("total_tokens"),
        "latency": round(perf_counter() - start, 4),

        # Manual evaluation fields
        "correctness": None,
        "faithfulness": None,
        "citation_accuracy": None,
        "review_notes": ""
    })

    return record


def save_results(records):

    RESULTS_PATH.write_text(
        json.dumps(
            records,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )


def print_summary(records):

    total = len(records)

    passed = sum(
        record["status_pass"]
        for record in records
    )

    print("\n========== EVALUATION SUMMARY ==========")

    print("Total questions:", total)
    print("Expected status passed:", passed)
    print(f"Status accuracy: {passed / total:.2%}")

    categories = sorted({
        record["category"]
        for record in records
    })

    print("\nCategory-wise status accuracy:")

    for category in categories:

        subset = [
            record for record in records
            if record["category"] == category
        ]

        correct = sum(
            record["status_pass"]
            for record in subset
        )

        print(f"{category}: {correct}/{len(subset)}")

    for metric in [
        "paper_coverage",
        "evidence_recall",
        "citation_validity"
    ]:

        values = [
            record[metric]
            for record in records
            if record[metric] is not None
        ]

        if values:

            print(
                f"Mean {metric}: "
                f"{mean(values):.2%}"
            )

    tokens = [
        record["total_tokens"]
        for record in records
        if record["total_tokens"] is not None
    ]

    print(
        "Mean latency:",
        f"{mean(r['latency'] for r in records):.4f}s"
    )

    print("Reported total tokens:", sum(tokens))

    print("\nResults saved to:", RESULTS_PATH)


def main():

    cases = json.loads(
        CASES_PATH.read_text(encoding="utf-8")
    )

    records = []

    pipeline = UnifiedPipeline()

    try:

        for index, case in enumerate(cases, start=1):

            print("\n" + "=" * 60)

            print(
                f"[{index}/{len(cases)}] "
                f"{case['id']}: {case['question']}"
            )

            record = evaluate_case(pipeline, case)

            records.append(record)

            # Save after every question
            save_results(records)

            print("Expected:", record["expected_status"])
            print("Actual:", record["actual_status"])

            print(
                "Result:",
                "PASS" if record["status_pass"] else "FAIL"
            )

            print("Latency:", record["latency"])
            print("Tokens:", record["total_tokens"])

            print("\nAnswer:", record["actual_answer"])

    finally:

        pipeline.close()

    print_summary(records)


if __name__ == "__main__":
    main()
