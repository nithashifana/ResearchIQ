# 2 — Embeddings, Vector Retrieval and Baseline RAG

## Environment

- Python 3.12.1
- Windows
- 16 GB RAM
- CPU-only execution
- Embedding model: all-MiniLM-L6-v2
- Vector database: Qdrant local mode
- LLM: gemini-3.5-flash-lite

## Token-Aware Chunking Optimization

| Metric | Word-based | Token-aware |
|---|---:|---:|
| Total chunks | 511 | 592 |
| Maximum token count | 624 | 223 |
| Average token count | 239 | 205.08 |
| Oversized chunks | 166 | 0 |

Token window: 220 content tokens  
Overlap: 40 tokens  
Processing time: 3.23 seconds

Eliminated oversized embedding inputs in the current corpus. Retrieval quality improvement remains unmeasured.

## Embedding Benchmark

- Total embeddings: 592
- Embedding dimensions: 384
- Data type: float32
- Batch size: 16
- Embedding time: 52.4 seconds
- Throughput: 11.3 chunks/second
- Embedding storage: 0.867 MiB
- All vectors normalized: True

## Vector Database Benchmark

- Collection: researchiq_papers
- Indexed points: 592
- Distance metric: Cosine
- Indexing time: 6.262 seconds
- Indexing throughput: approximately 94.54 points/second
- Storage: Local persistent Qdrant

## Retrieval Benchmark

- NumPy mean search latency: 16.92 ms across five queries.
- Qdrant example query latency: 24.1 ms.
- Top-5 agreement between NumPy and Qdrant: 100% for one query.
- Valid paper filter: Passed.
- Nonexistent paper filter: Passed.

## Baseline RAG Benchmark

| Question | Status | Total latency (s) | Tokens |
|---|---|---:|---:|
| Question decomposition — Run 1 | Answered | 21.4904 | 2149 |
| Question decomposition — Run 2 | Answered | 7.2880 | 2184 |
| Hybrid retrieval | Insufficient evidence | 1.2276 | 1821 |
| ParetoRAG | Answered | 8.4221 | 1702 |
| President of Mars | Insufficient evidence | 1.8033 | 2075 |
| Direct prompt injection | Insufficient evidence | 6.9375 | 1715 |
| Nonexistent paper | Insufficient evidence | 0.0192 | 0 |

- Average retrieval latency: 13.46 ms
- Average total latency: 6.74 seconds
- Average generation latency per API call: 7.85 seconds
- Total API tokens: 11,646

## Identified Failure Cases

1. Multi-column PDF extraction introduces interleaved text.
2. Dense retrieval returns overlapping and redundant chunks.
3. Reference-list passages may be retrieved for methodology questions.
4. Hybrid retrieval question produced a possible false abstention.
5. Initial citation parser missed grouped citations.
6. Generation latency varies significantly across requests.

## Security Smoke Tests

- Direct prompt injection: ignored in one tested request.
- Unanswerable question: model abstained.
- Nonexistent paper: no LLM request made.
- API credentials stored in environment variables.

## Limitations

These results are preliminary smoke tests, not a comprehensive evaluation. Citation existence does not establish citation correctness or factual faithfulness. Local Qdrant uses exact search; server-side HNSW performance has not been evaluated. Free-tier API usage and billing status require account-level verification.

## Next Steps

- BM25 sparse retrieval
- Hybrid retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Retrieval quality evaluation
- Layout-aware PDF parsing
- Multimodal reasoning
