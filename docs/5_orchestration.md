# Day 5 — Intelligent RAG Orchestration

## Objective

Transform ResearchIQ into a unified research assistant capable of automatic query routing, paper identification, cross-paper comparison, research gap identification, and reliable answer generation.

## Implemented Features

- Rule-based query routing
- Automatic paper identification using aliases and metadata
- Unified text and visual RAG pipeline
- Shared LLM client
- Lazy pipeline initialization
- Paper-aware retrieval
- Rule-based query decomposition and rewriting
- Cross-paper comparison
- Dedicated task-specific system prompts
- Research gap identification
- Query expansion
- Multi-paper citation coverage validation
- Input validation and prompt injection detection
- Bounded exponential backoff for transient API failures

## Architecture

User Query → Input Guardrails → Query Router → Paper Resolver → Appropriate Retrieval Workflow → Evidence Construction → Gemini → Citation Validation → Grounded Answer

### Supported Workflows

- Text question answering
- Visual question answering
- Cross-paper comparison
- Research gap synthesis

## New Modules

| Module | Responsibility |
|---|---|
| query_router.py | Intent classification |
| paper_resolver.py | Paper entity resolution |
| query_decomposer.py | Targeted retrieval queries |
| unified_pipeline.py | Workflow orchestration |
| guardrails.py | Input validation |
| test_orchestration.py | Automated workflow tests |

## Benchmark Results

| Component | Result |
|---|---|
| Query router smoke tests | 10/10 |
| Paper resolver smoke tests | 12/12 |
| Unified pipeline smoke tests | 5/5 |
| Cross-paper comparison smoke tests | 3/3 |
| Research gap smoke tests | 3/3 |
| New automated tests | 38/38 |
| Total automated tests | 109/109 |

### Performance

| Component | Latency |
|---|---:|
| Query routing — 10 queries | 1.4700 ms |
| Paper resolution — 12 queries | 1.5791 ms |
| Unified successful answers — mean | 3.36 s |
| Cross-paper comparison — mean | 2.32 s |
| Research gap generation — mean | 3.26 s |
| Full automated test suite | 9.58 s |

## Problems Encountered and Solutions

### Incorrect Visual Paper Retrieval

Automatic paper identification and metadata filtering resolved the observed MS-RAG visual retrieval mismatch.

### Cross-Paper Over-Abstention

Initially, all three comparison questions returned insufficient evidence.

Solutions:

- Paper-specific query decomposition
- Balanced per-paper retrieval
- Dedicated comparison system prompt
- Grounded partial comparisons
- Citation coverage validation

After these changes, all three comparison smoke tests produced answers with citations from every requested paper.

### Temporary API Failures

Implemented a maximum of three application-level attempts with exponential backoff for retryable server errors.

Quota errors are not retried by the application retry wrapper.

Retry behavior was verified using mocked API responses.

### Guardrail Regex Failure

An automated test identified an unsupported variation of a developer-mode injection attempt.

Updated the regex to accept optional intervening words and flexible whitespace.

All 109 automated tests passed after the correction.

## Security

- Environment-based API key configuration
- Input length and type validation
- Basic prompt injection detection
- Untrusted evidence instructions
- Citation validation
- Insufficient-evidence handling
- No execution of LLM-generated commands

## Design Decisions

- Reused existing text and multimodal RAG components.
- Shared a single Gemini client.
- Retained BM25 as the provisional default retrieval mode.
- Limited cross-paper comparison to three papers.
- Used one generation request per normal successful workflow, excluding retries.
- Avoided unnecessary frameworks and dependencies.

## Known Limitations

- Rule-based routing may misclassify ambiguous queries.
- Alias matching does not cover every spelling variation.
- Regex guardrails cannot prevent every prompt injection.
- Cross-paper visual comparison is not supported.
- Citation coverage does not guarantee factual correctness.
- Research gap suggestions may overstate novelty.
- Broad research gap queries do not guarantee complete corpus coverage.
- Bibliography chunks may occasionally appear in retrieval results.
- Dense retrieval performance requires further investigation.
- Automated tests and smoke tests do not establish independent answer accuracy.

## Day 5 Status

Implementation completed.

Total automated tests: 109 passed.

Next milestone: comprehensive RAG evaluation and optimization.