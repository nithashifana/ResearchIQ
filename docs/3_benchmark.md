# 3 — Advanced Retrieval and Evaluation

## Objective

Improve retrieval quality and computational efficiency through sparse retrieval, hybrid retrieval, reranking and empirical evaluation.

## Implemented Features

- BM25 keyword retrieval
- Conservative stop-word removal
- Reciprocal Rank Fusion (RRF)
- Hybrid retrieval
- Cross-encoder reranking
- Configurable retrieval modes
- Lazy model initialization
- Automated retrieval evaluation
- RAG pipeline integration

## Configuration

| Parameter | Value |
|---|---|
| Research papers | 8 |
| Indexed chunks | 592 |
| Dense candidates | 20 |
| Sparse candidates | 20 |
| RRF constant | 60 |
| Reranking candidates | 20 |
| Final Top-K | 5 |
| Reranker | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Execution device | CPU |
| Default retrieval mode | BM25 (provisional) |

## Retrieval Benchmark

| Method | Precision@5 | Recall@5 | MRR@5 | Latency (ms) |
|---|---:|---:|---:|---:|
| Dense | 0.100 | 0.208 | 0.312 | 35.36 |
| BM25 | 0.400 | 0.792 | 0.458 | 3.36 |
| Hybrid | 0.150 | 0.250 | 0.500 | 38.93 |
| Hybrid + Reranking | 0.300 | 0.542 | 0.562 | 1998.65 |

Evaluation was conducted on four development questions with provisional passage-level relevance annotations. Results are not independent test-set accuracy estimates.

## Stop-Word Optimization

Across two development questions, the average proportion of retrieved passages belonging to the expected paper improved from 30% to 90%.

## Architecture Decision

BM25 is the provisional default because it achieved the highest precision and recall with the lowest latency in the development benchmark.

Dense, hybrid and reranking modes remain available for comparison and alternative retrieval requirements.

Lazy initialization prevents unnecessary neural model loading.

## End-to-End Smoke Tests

| Test | Result |
|---|---|
| Hybrid retrieval question | Unexpected abstention |
| ParetoRAG | Answered with citations |
| Query decomposition | Answered with citations |
| Unanswerable question | Correct abstention |
| Direct prompt injection | Passed smoke test |
| Nonexistent paper filter | Correct abstention without API call |

## Automated Testing

40 automated tests passed in 13.40 seconds.

## Known Limitations

- Multi-column PDF text extraction introduces reading-order errors.
- Hybrid retrieval may demote relevant keyword matches during rank fusion.
- Cross-encoder reranking introduces additional CPU latency.
- Relevant retrieved passages do not guarantee successful answer generation.
- Citation ID validation does not establish factual faithfulness.
- Evaluation annotations are incomplete and the development dataset is small.

## Future Improvements

Improve layout-aware PDF extraction, visual understanding and comprehensive retrieval and generation evaluation.