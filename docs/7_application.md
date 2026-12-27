# Day 7 — Streamlit application

## Design

Streamlit connects directly to UnifiedPipeline without a separate API server. A navy theme uses native Streamlit configuration. Lazy imports and lazy per-session pipeline initialization keep startup light. Session state preserves messages and evidence during reruns; New Chat clears messages. Previous messages are not supplied as generation context.

## Features

Paper selection maps display names to P01–P08 or automatic resolution. Text retrieval supports BM25, dense, hybrid and reranking. Visual routing is independent of text retrieval mode. Supporting Evidence panels display citation IDs, paper/page information, original chunks, extracted image previews, captions and nearby text. Response Analytics displays backend latency, reported tokens, route and citation counts. User-facing errors are sanitized and terminal logging records error classes and API codes. The application is a local single-user prototype.

## Verification

Initial chat smoke tests confirmed text QA, figure interpretation and explicit injection rejection. Hybrid QA and cross-paper comparison were also demonstrated. The final UI checklist has eight functional checks marked complete by the user; four of eight UI-behavior checks were marked complete. Final Day 7 regression output, syntax check, dependency check and remaining UI checks were not supplied when this document was prepared. Latest confirmed backend suite: 109 tests passed on Day 6. These are not automated UI tests.

## Run locally

From the project root after following README corpus setup and configuring environment variables:

```powershell
python -m streamlit run streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

## Deployment considerations

Do not expose the local server directly to the public internet. Hosted deployment requires secrets, corpus preparation, model downloads, sufficient RAM, quota protection and safe resource lifecycle/concurrency management. Local Qdrant may lock its storage when opened by more than one client. No public deployment is claimed. A local recorded demo is a practical submission option if hosting is unavailable.
