from app.retrieval.embeddings import EmbeddingModel
from app.retrieval.similarity import cosine_similarity


def main():

    model = EmbeddingModel()

    query = "How does RAG improve factual accuracy?"

    sentences = [
        "How does RAG improve factual accuracy?",
        "Retrieval augmentation reduces hallucinations.",
        "External knowledge improves language model answers.",
        "Neural networks contain trainable parameters.",
        "I enjoy playing football."
    ]

    query_vector = model.embed_text(query)

    sentence_vectors = model.embed_batch(sentences)

    results = []

    for sentence, vector in zip(
        sentences, sentence_vectors
    ):

        score = cosine_similarity(
            query_vector,
            vector
        )

        results.append((sentence, score))

    results.sort(
        key=lambda item: item[1],
        reverse=True
    )

    print("\nQuery:", query)
    print("\nSimilarity results:\n")

    for sentence, score in results:
        print(f"{score:.4f} | {sentence}")


if __name__ == "__main__":
    main()
