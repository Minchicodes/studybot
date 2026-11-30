
from src.vector_store.chroma_store import search_chunks

query = "What is regression in machine learning?"

thresholds = [None, 0.30, 0.50, 0.60, 0.70, 0.80]

for threshold in thresholds:

    results = search_chunks(
        query=query,
        n_results=10,
        min_similarity=threshold,
    )

    print("\n" + "=" * 60)
    print("THRESHOLD:", threshold)
    print("RESULTS RETURNED:", len(results))
    print("=" * 60)

    for rank, result in enumerate(results, start=1):
        print(
            f"Rank {rank} | "
            f"Similarity: {result['similarity']:.4f} | "
            f"Page: {result['metadata']['page_number']}"
        )
