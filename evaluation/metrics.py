def precision_at_k(retrieved_ids, relevant_ids, k=5):

    if k <= 0:
        raise ValueError("K must be positive")

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    hits = retrieved & relevant

    return len(hits) / k


def recall_at_k(retrieved_ids, relevant_ids, k=5):

    if k <= 0:
        raise ValueError("K must be positive")

    retrieved = set(retrieved_ids[:k])
    relevant = set(relevant_ids)

    if not relevant:
        return 0.0

    hits = retrieved & relevant

    return len(hits) / len(relevant)


def reciprocal_rank(retrieved_ids, relevant_ids, k=5):

    relevant = set(relevant_ids)

    for rank, chunk_id in enumerate(
        retrieved_ids[:k],
        start=1
    ):

        if chunk_id in relevant:
            return 1.0 / rank

    return 0.0
