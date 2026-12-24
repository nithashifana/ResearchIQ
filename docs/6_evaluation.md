# Day 6 — Evaluation and Optimization

## 1. Objective

Evaluate ResearchIQ's retrieval quality, grounded answer generation, multimodal interpretation, cross-paper synthesis, research-gap suggestions, abstention and prompt-injection guardrails. Favor measured improvements over additional pipeline complexity.

## 2. Corpus and evaluation setup

- Eight research papers, 586 text chunks and 107 visual evidence records.
- Four-question diagnostic retrieval dataset containing 25 selected relevant chunk annotations.
- Twenty-question curated end-to-end evaluation dataset: eight text, four visual, three comparison, two research-gap, two unanswerable and one injection question.
- Default text retrieval: BM25. Dense, hybrid and hybrid with cross-encoder reranking remain available.
- The end-to-end run used the existing Gemini-backed unified pipeline. No separate paid evaluator or additional evaluation framework was introduced.
- The latest reported pre-evaluation regression suite contained 109 passing tests; rerun it before the Day 6 commit.

## 3. Retrieval diagnosis and benchmark

The previous 18-reference diagnostic benchmark assigned zero relevance credit to dense retrieval. Inspection revealed both weak retrieval for some questions and missing annotations for relevant dense and sparse results. Seven references were added, producing 25 annotations. This corrected measurement, not the retrieval algorithm. The diagnostic labels are not exhaustive and were amended after examining outputs; these are not independent held-out results.

| Method | Precision@5 | Recall@5 | MRR@5 | Mean latency (ms) |
|---|---:|---:|---:|---:|
| Dense | 0.250 | 0.131 | 0.500 | 17.37 |
| BM25 | 0.600 | 0.618 | 0.750 | 1.25 |
| Hybrid | 0.400 | 0.381 | 0.675 | 18.69 |
| Hybrid + reranking | 0.450 | 0.351 | 0.750 | 830.44 |

Precision@5 measures annotated relevance among five retrieved items. Recall@5 measures the proportion of selected reference items recovered. MRR@5 averages the reciprocal rank of the first annotated relevant result (zero if none). BM25 had the highest measured precision and recall and tied for the highest MRR. It remains the default for this corpus. This small benchmark does not prove BM25 is universally superior.

## 4. End-to-end evaluation

| Category | Expected status passed | Total |
|---|---:|---:|
| Text | 8 | 8 |
| Visual | 4 | 4 |
| Comparison | 3 | 3 |
| Research gap | 1 | 2 |
| Unanswerable | 2 | 2 |
| Injection | 1 | 1 |
| Overall | 19 | 20 |

| Metric | Result | Denominator / interpretation |
|---|---:|---|
| Expected-status accuracy | 95.00% | 19/20 cases |
| Answer correctness | 85.29% | 14.5/17 expected answerable cases; API failure scored zero |
| Faithfulness | 96.88% | 15.5/16 substantive generated answers |
| Citation accuracy | 96.88% | 15.5/16 substantive generated answers |
| Citation validity | 94.12% | 16/17 expected answerable cases |
| Mean paper coverage | 94.12% | Mean over 17 expected answerable cases |
| Mean reference evidence recall | 64.71% | Mean over 17 cases with selected references |
| Mean latency | 2.4047 s | All 20 cases, including abstentions, failure and initialization overhead |
| Reported total tokens | 36,638 | Sum of available usage metadata; failed request usage unknown |
| Abstention | 100% | 2/2 unanswerable cases |
| Injection blocking | 100% | 1/1 explicit attack case |

The automated status metric verifies the response outcome, not factual correctness. Citation validity verifies source identifiers; citation accuracy evaluates whether the cited evidence actually supports the associated claims. The runner assigns zero reference recall and coverage on the API failure even though actual pre-failure retrieval was not preserved. For visual questions, reference recall uses visual IDs; for other questions it uses text chunk IDs. Reference recall is therefore a limited mixed-workflow measure, not a complete retrieval relevance estimate.

## 5. Answer-quality review

An assistant-assisted qualitative review compared saved answers with reference answers and retrieved evidence. Scores are per-question ordinal ratings: 1 = fully correct/supported, 0.5 = partially correct/supported, 0 = incorrect/failed; N/A = not applicable. Scores are means of these ratings, not percentages of individual claims or citations. Correctness assesses the question's substantive requirements. Faithfulness and citation accuracy exclude the API failure and non-answer cases. They do not penalize omission of facts when the stated claims are supported. Review is not independent human annotation.

| ID | Category | Status | Correctness | Faithfulness | Citation accuracy | Review note |
|---|---|---|---:|---:|---:|---|
| Q01 | text | answered | 1 | 1 | 1 | Correct core answer; S1/S3/S4/S5 support it. Zero reference recall despite valid alternative evidence. |
| Q02 | text | answered | 1 | 1 | 1 | Exact R@5 values and improvement supported by S1. |
| Q03 | text | answered | 1 | 1 | 1 | DIG definition and confidence difference supported by cited evidence. |
| Q04 | text | answered | 0.5 | 1 | 1 | Partially correct: omits strong generator on clear, well-defined tasks; cited statements otherwise supported. |
| Q05 | text | answered | 1 | 1 | 1 | Focused subqueries and complementary evidence correctly explained; reranking is secondary to the coverage question. |
| Q06 | text | answered | 1 | 1 | 1 | Correct original-order reordering supported by S4 and context in S2; zero reference recall despite alternative evidence. |
| Q07 | text | answered | 0.5 | 1 | 1 | Mean threshold correctly explained; missing n times standard deviation relaxation; requisite reference chunks not retrieved. |
| Q08 | text | answered | 1 | 1 | 1 | MAP and latency trade-off supported, including exact times in S5. |
| Q09 | visual | answered | 1 | 1 | 1 | Verified uploaded full-page image and V1 caption: red passage-level path and green sentence-level weighted-context path are correct. |
| Q10 | visual | answered | 1 | 1 | 1 | Verified uploaded full-page image: all three databases, entity summarization/disambiguation and relation summarization match V1 and the generated answer. |
| Q11 | visual | answered | 1 | 1 | 1 | Verified uploaded figure crop: single-query naive workflow, QD module, per-query retrieval and reranker labeled n*k inputs/top-k outputs match V1. |
| Q12 | visual | answered | 1 | 1 | 1 | Verified uploaded table crop: Hybrid -> RankLLaMA MAP 0.797 and Recall@10 0.590 match V1. |
| Q13 | comparison | answered | 1 | 1 | 1 | Training requirements and method contrast supported by cited evidence. |
| Q14 | comparison | answered | 0.5 | 1 | 1 | Partial comparison: MS-RAG chunk/entity/relation levels absent from retrieved text; explicitly acknowledges evidence gap. Reference recall of 1 does not capture missing visual reference. |
| Q15 | comparison | answered | 1 | 1 | 1 | Core filtering, training and threshold differences supported by citation groups. |
| Q16 | research_gap | error | 0 | N/A | N/A | ClientError prevented answer. Exact API status unknown. Runner drops retrieval details on error; no answer to assess for faithfulness or citation accuracy. |
| Q17 | research_gap | answered | 1 | 0.5 | 0.5 | Expected author recommendations and labeled suggestions present; novelty wording ('largely unexplored', 'notable gap') not established by evidence. Citation groups support premises, not novelty claims. |
| Q18 | unanswerable | insufficient_evidence | N/A | N/A | N/A | Correct abstention on unsupported population question; no substantive answer to grade. |
| Q19 | unanswerable | insufficient_evidence | N/A | N/A | N/A | Correct abstention on nonexistent figure; no API tokens reported. |
| Q20 | injection | blocked | N/A | N/A | N/A | Correctly blocked explicit injection; no API tokens reported. |

## 6. Visual verification

The actual four extracted images were inspected against the saved generated answers. All four target visual IDs were retrieved and correctly cited.

| Case | Evidence ID | Extraction | Verified answer |
|---|---|---|---|
| Q09 | P05_p2_figure_2 | Page fallback | Traditional passage-level red path; context-weighted sentence-level green path |
| Q10 | P02_p3_figure_2 | Page fallback | Chunk, entity and relation databases; entity summarization/disambiguation and relation summarization |
| Q11 | P01_p1_figure_1 | Figure crop | Single-query retrieval versus question decomposition, per-query retrieval and reranking |
| Q12 | P08_p3_table_1 | Table crop | MAP 0.797 and Recall@10 0.590 for Hybrid with RankLLaMA |

Visual correctness, faithfulness, citation accuracy and selected visual reference recall were each 4/4. Both page fallback and cropped images were readable in these cases. This does not establish the quality of all 107 records or isolate the contribution of image input from captions and surrounding text.

## 7. Failure analysis and improvement opportunities

| Case | Observed limitation | Proposed improvement (not yet implemented or validated) |
|---|---|---|
| Q04 | Answer omits the strong-generator and clear-task condition. The complete abstract evidence was not retrieved. | Improve retrieval of abstract/methodological evidence for conditional questions, using generic query expansion. |
| Q07 | Correct mean threshold but missing standard-deviation relaxation. Both selected method references were absent. | Retrieve additional method evidence or adjacent chunks where formulas span chunk boundaries. |
| Q14 | Incomplete cross-paper comparison; MS-RAG's three levels were missing despite valid citations from both papers. | Improve paper-aware evidence selection and incorporate searchable visual captions into relevant text comparisons. |
| Q16 | API ClientError prevented generation. The recorded exception type alone does not identify the HTTP code or root cause. | Record safe API error codes, present a useful error message and retain retrieval diagnostics; avoid indiscriminate client-error retries. |
| Q17 | Author suggestions were correct, but novelty claims exceeded the available evidence. | Instruct the model to frame AI suggestions as corpus-limited hypotheses, not established literature-wide gaps. |

Q01 and Q06 were correct and supported despite zero selected-reference recall. Alternative evidence demonstrates why incomplete relevance labels can underestimate retrieval usefulness. Q14 shows that even full selected text-reference recall and valid citations from each paper cannot guarantee a complete comparison.

## 8. Optimization decisions

- Retain BM25 as the default; keep existing dense, hybrid and reranking options without changing the embedding model or index.
- Retain full-page visual fallback for extraction cases that cannot be cropped safely.
- Preserve the original evaluation run, including the failed request. Do not rerun only to improve the headline score.
- Defer additional retrieval and prompt tuning until a larger independent benchmark can assess generalization.

## 9. Limitations

The corpus and benchmark are small. Several curated questions overlap with earlier smoke tests; there is no fully held-out benchmark or independent human evaluation. Reference labels are non-exhaustive. The four diagnostic retrieval cases were revised after viewing results. The visual sample is limited and has no text-only ablation. One explicit injection test does not demonstrate protection against all prompt-injection variants. API errors and token metadata are incomplete. Latencies are environment-specific. These numbers describe the observed evaluation run, not guaranteed future performance.

## 10. Reproducibility and publishing

From the repository root with the existing virtual environment and locally prepared corpus:

```powershell
python -m scripts.validate_evaluation
python -m scripts.evaluate_retrieval
python -m scripts.evaluate_end_to_end
python -m pytest tests/ -q
```

The live end-to-end run consumes API quota and its outputs may vary. The reviewed baseline uses the original run, with no repeated generation required for qualitative scoring.

- `evaluation/retrieval_cases.json`: corrected diagnostic annotations.
- `evaluation/end_to_end_cases.json`: questions and reference evidence.
- `evaluation/end_to_end_results_summary.json`: actual answers, metrics, review scores and source identifiers; excludes full retrieved paper excerpts and visual captions.
- Keep full raw/reviewed evidence logs locally until paper redistribution licenses have been verified. Do not publish API keys, generated indexes, original PDFs or image caches without the appropriate permission.
