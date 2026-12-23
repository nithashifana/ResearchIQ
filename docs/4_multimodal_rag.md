# 4 — Multimodal RAG and Layout-Aware Ingestion

## Objective

Extend ResearchIQ from text-based retrieval-augmented generation to multimodal scientific research question answering, supporting figures, architecture diagrams, experimental charts and tables.

## Implemented Features

- Layout-aware PDF text extraction.
- Two-column scientific document reading-order correction.
- Figure and table caption detection.
- Individual visual-region rendering.
- Full-page fallback for complex vector graphics.
- Searchable visual evidence metadata.
- Caption-weighted BM25 visual retrieval.
- Rule-based visual intent detection.
- Exact figure and table reference matching.
- Gemini multimodal inference.
- Shared text and multimodal LLM client.
- Visual citation extraction and validation.
- Graceful handling of missing visual evidence.
- Regenerated text embeddings and Qdrant index.
- Updated retrieval relevance annotations.

## Visual Extraction Benchmark

| Metric | Result |
|---|---:|
| Research papers processed | 8 |
| Papers with detected visual evidence | 8 |
| Figure records | 61 |
| Table records | 46 |
| Total visual records | 107 |
| Individual figure crops | 6 |
| Individual table crops | 43 |
| Full-page fallbacks | 58 |
| Failed pages | 0 |
| Missing images | 0 |
| Extraction time | 26.21 seconds |

Visual records may share full-page images. The number of records does not necessarily equal the number of unique image files.

## Visual Retrieval

Visual retrieval uses two BM25 indexes:

- Caption relevance: 60% score weight.
- Full-content relevance: 40% score weight.

Metadata filtering supports paper ID, visual type and visual number.

The initial weights are heuristic and have not been comprehensively optimized.

## Multimodal Generation Benchmark

| Test | Result | Total latency |
|---|---|---:|
| Question decomposition architecture | Answered | 4.1412 s |
| ParetoRAG architecture | HTTP 503 | N/A |
| Numerical table interpretation | Answered | 4.6239 s |
| Nonexistent Figure 99 | Correct abstention | 0.0006 s |

The earlier standalone ParetoRAG multimodal experiment succeeded.

The numerical table test correctly returned MAP 0.797, Recall@10 0.590 and execution time 84.37 seconds for Hybrid + RankLLaMA.

Mean successful visual generation latency: 4.38 seconds.

Mean token consumption for the two successful visual pipeline requests: 2,199 tokens.

Missing visual evidence resulted in zero Gemini API calls.

## Layout-Aware Text Ingestion

The original text extraction method interleaved content from multiple columns in some scientific PDFs.

A bounding-box-based layout parser was introduced to improve reading order.

| Metric | Result |
|---|---:|
| Previous text chunks | 592 |
| Updated text chunks | 586 |
| Embedding dimension | 384 |
| Embedding generation time | 25.32 s |
| Embedding throughput | 23.15 chunks/s |
| Qdrant indexed points | 586 |
| Indexing time | 4.713 s |

## Qdrant Persistence Issue

During index rebuilding, the collection retained 592 points despite an expected count of 586 and reset logic.

The issue was resolved by preserving the previous storage directory as a backup and rebuilding into fresh local storage.

Persistent point count was subsequently verified as 586.

The precise underlying storage defect was not independently confirmed.

## Updated Text RAG Smoke Tests

| Question | Outcome | Total latency |
|---|---|---:|
| Hybrid retrieval, unrestricted | Answered | 1.5548 s |
| Hybrid retrieval, P08 filter | Answered | 2.1968 s |
| ParetoRAG | Answered | 3.5811 s |
| Query decomposition | Answered | 1.4424 s |
| Population of Mars | Correct abstention | 1.2111 s |

The hybrid retrieval question previously caused an unnecessary abstention. After layout-aware ingestion and index rebuilding, it produced a grounded answer in both filtered and unrestricted retrieval.

This suggests improved ingestion contributed to better generation behaviour, although generation variability was not controlled.

## Retrieval Evaluation

Four evaluation questions with 18 provisional relevance annotations were used.

| Method | Precision@5 | Recall@5 | MRR@5 | Latency (ms) |
|---|---:|---:|---:|---:|
| Dense | 0.000 | 0.000 | 0.000 | 14.70 |
| BM25 | 0.500 | 0.625 | 0.625 | 1.21 |
| Hybrid | 0.200 | 0.292 | 0.425 | 15.98 |
| Hybrid + Reranking | 0.300 | 0.333 | 0.562 | 814.68 |

BM25 remains the provisional default because it achieved the best measured retrieval quality and lowest latency.

## Automated Testing

| Component | Passed tests |
|---|---:|
| Ingestion | 10 |
| Vector retrieval | 9 |
| Text generation | 21 |
| Advanced retrieval | 17 |
| Multimodal RAG | 14 |
| **Total** | **71** |

Full test suite execution time: 22.93 seconds.

## Known Limitations

1. Complex vector figures frequently require full-page rendering.
2. PDF table extraction may incorrectly merge cells.
3. Unfiltered named-method queries may retrieve visuals from unrelated papers.
4. Dense retrieval failed to retrieve annotated evidence in the current four-question benchmark.
5. Relevance annotations are incomplete and partially informed by previous retrieval results.
6. Day 3 and Day 4 retrieval scores are not directly comparable because the corpus and annotations changed.
7. Gemini requests may encounter temporary service availability failures.
8. Citation ID validation does not guarantee factual faithfulness.
9. One text response described slightly different generation metrics as equivalent.
10. Independent visual faithfulness verification and comprehensive evaluation remain pending.

## Outcome

ResearchIQ now supports text and multimodal scientific question answering with inspectable evidence, visual citations, numerical interpretation, retrieval benchmarking and graceful missing-evidence handling.

## Next Steps

- Intelligent query routing.
- Automatic paper identification.
- Cross-paper comparison.
- Research gap synthesis.
- Bounded API retry handling.
- Comprehensive evaluation.
- Streamlit user interface.