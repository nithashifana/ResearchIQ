from qdrant_client import QdrantClient, models


def main():

    client = QdrantClient(":memory:")

    client.create_collection(
        collection_name="demo",
        vectors_config=models.VectorParams(
            size=3,
            distance=models.Distance.COSINE
        )
    )

    client.upsert(
        collection_name="demo",
        points=[
            models.PointStruct(
                id=1,
                vector=[1.0, 0.0, 0.0],
                payload={"text": "Document A"}
            ),
            models.PointStruct(
                id=2,
                vector=[0.8, 0.2, 0.0],
                payload={"text": "Document B"}
            ),
            models.PointStruct(
                id=3,
                vector=[0.0, 0.0, 1.0],
                payload={"text": "Document C"}
            )
        ]
    )

    results = client.query_points(
        collection_name="demo",
        query=[1.0, 0.0, 0.0],
        limit=3,
        with_payload=True
    ).points

    for result in results:
        print(
            result.id,
            result.score,
            result.payload
        )

    client.close()


if __name__ == "__main__":
    main()
