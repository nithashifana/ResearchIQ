from app.retrieval.retrieval_manager import RetrievalManager


def main():

    retriever = RetrievalManager()

    query = "Compare ParetoRAG and MS-RAG"

    cases = [
        ("P05", query),
        ("P02", query),
        ("P05", "ParetoRAG method framework retrieval approach"),
        ("P02", "MS-RAG method framework retrieval approach")
    ]

    try:

        for paper_id, retrieval_query in cases:

            print("\n" + "=" * 60)
            print("Paper:", paper_id)
            print("Query:", retrieval_query)

            chunks = retriever.retrieve(
                query=retrieval_query,
                paper_id=paper_id,
                mode="bm25",
                top_k=3
            )

            for chunk in chunks:

                print("\nChunk:", chunk["chunk_id"])
                print("Score:", chunk["score"])
                print("Evidence:", chunk["text"])

    finally:
        retriever.close()


if __name__ == "__main__":
    main()
