from src.vector_store.chroma_store import search_chunks

query = "What is regression in machine learning?"

results = search_chunks(
    query=query,
    n_results=10,
    where={
        "page_number": {"$gte": 4}
    },
)

for result in results:
    print(
        f"Page: {result['metadata']['page_number']} | "
        f"Similarity: {result['similarity']:.4f}"
    )
    print(result["content"][:200])
    print("-" * 60)