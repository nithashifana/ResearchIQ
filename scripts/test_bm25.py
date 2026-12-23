from rank_bm25 import BM25Okapi

documents = [
    "RAG retrieves relevant documents",
    "Hybrid retrieval combines keyword and semantic search",
    "BM25 is a keyword retrieval algorithm",
    "Deep learning uses neural networks",
    "Hybrid retrieval improves document retrieval"
]

tokenized_docs = [
    doc.lower().split()
    for doc in documents
]

bm25 = BM25Okapi(tokenized_docs)

query = "hybrid retrieval"

scores = bm25.get_scores(
    query.lower().split()
)

results = sorted(
    zip(documents, scores),
    key=lambda item: item[1],
    reverse=True
)

for document, score in results:
    print(f"{score:.4f} | {document}")

