
from src.vector_store.chroma_store import search_chunks


query = "What is the difference between regression and classification?"

for k in [1, 3, 5, 10]:
    results = search_chunks(query=query, n_results=k)

    print("\n" + "=" * 60)
    print(f"TOP K = {k}")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):
        print(
            f"Rank {rank} | "
            f"Similarity: {result['similarity']:.4f} | "
            f"Page: {result['metadata']['page_number']}"
        )
        print(result["content"][:200])


# for query in queries:
#     print("\n" + "=" * 70)
#     print("QUERY:", query)
#     print("=" * 70)

#     results = search_chunks(query=query, n_results=3)

#     for rank, result in enumerate(results, start=1):
#         print(f"\nRank: {rank}")
#         print("Similarity:", round(result["similarity"], 4))
#         print("Page:", result["metadata"]["page_number"])
#         print("Content:", result["content"][:250])
