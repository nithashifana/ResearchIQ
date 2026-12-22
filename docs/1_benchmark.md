# 1 - Ingestion Benchmark

## Development Environment

- Operating system: Windows
- Python: 3.12.1
- RAM: 16 GB
- GPU: No dedicated GPU
- Processing: CPU-based
- External API cost: Zero

## Ingestion Configuration

- PDF parser: PyMuPDF
- Chunking: Sliding window
- Chunk size: 150 words
- Chunk overlap: 30 words
- Visual rendering: 150 DPI
- Output format: JSON and PNG

## Experiment 1 — Single Paper

| Metric | Result |
|---|---:|
| Papers | 1 |
| Pages | 19 |
| Extracted words | 9862 |
| Text chunks | 87 |
| Visual records | 19 |
| Processing time | 2.31 seconds |
| Failed papers | 0 |

## Experiment 2 — Eight Research Papers

| Metric | Result |
|---|---:|
| Papers | 8 |
| Pages | 107 |
| Text chunks | 511 |
| Visual records | 107 |
| Processing time | 14.04 seconds |
| Pages per second | 7.62 |
| Chunks per second | 36.40 |
| Failed papers | 0 |
| Ingestion success rate | 100% |

## Limitations

- Word-based rather than token-aware chunking.
- No OCR implementation.
- No individual figure or table detection.
- No semantic chunking.
- No incremental ingestion.
- Full-page rendering without visual understanding.
- Benchmarks represent single executions on a small dataset.
- Extraction correctness and retrieval accuracy are not yet evaluated.

## Conclusion

The baseline ingestion pipeline successfully processed eight research papers, producing 511 text chunks and 107 page images in 14.04 seconds on a CPU-only laptop.

## Automated Test Results

- Total tests: 33
- Passed: 33
- Failed: 0
- Execution time: 10.90 seconds
- Ingestion tests: 10
- Retrieval tests: 9
- Generation tests: 14

## Bug Fixes

- Fixed grouped citation extraction.
- Added validation for invalid grouped citations.
- Updated deprecated embedding dimension method.
- Added graceful CLI interruption handling.

## Retrieval Failure Analysis

Query:
What is hybrid retrieval and how does it improve RAG?

Observation:
The dedicated hybrid retrieval paper (P08)
was absent from the top five retrieved chunks.

The model abstained due to insufficient evidence.

Potential improvements:
- BM25 sparse retrieval
- Hybrid retrieval
- Reciprocal Rank Fusion
- Cross-encoder reranking
- Layout-aware PDF extraction