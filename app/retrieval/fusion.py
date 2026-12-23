def reciprocal_rank_fusion(
    ranked_lists: list[list[dict]],
    k: int = 60
) -> list[dict]:

    """Combine retrieval results using their rank positions."""

    if k <= 0:
        raise ValueError("RRF constant must be positive")

    fused_results = {}

    for results in ranked_lists:

        seen = set()

        for rank, result in enumerate(results, start=1):

            chunk_id = result["chunk_id"]

            if chunk_id in seen:
                continue

            seen.add(chunk_id)

            if chunk_id not in fused_results:

                fused_results[chunk_id] = result.copy()
                fused_results[chunk_id]["score"] = 0.0

            fused_results[chunk_id]["score"] += (
                1.0 / (k + rank)
            )

    return sorted(
        fused_results.values(),
        key=lambda result: (
            -result["score"],
            result["chunk_id"]
        )
    )

