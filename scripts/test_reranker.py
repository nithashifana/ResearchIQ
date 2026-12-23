from sentence_transformers import CrossEncoder
from time import perf_counter


model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L6-v2",
    device="cpu"
)

query = "What is hybrid retrieval?"

documents = [
    "Hybrid retrieval combines sparse keyword "
    "search and dense semantic search.",

    "RAG uses external documents to generate answers.",

    "Football is a popular international sport.",

    "BM25 ranks documents using keyword relevance.",

    "Combining lexical and semantic retrieval "
    "can improve evidence coverage."
]

pairs = [
    (query, document)
    for document in documents
]

start = perf_counter()

scores = model.predict(
    pairs,
    batch_size=8,
    show_progress_bar=False
)

elapsed = perf_counter() - start

results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

for document, score in results:

    print(f"{score:.4f} | {document}")

print(f"\nReranking latency: {elapsed:.4f}s")
