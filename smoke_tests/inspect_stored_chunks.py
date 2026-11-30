
from src.vector_store.chroma_store import get_chroma_collection

collection = get_chroma_collection()

results = collection.get(
    limit=3,
    include=["documents", "metadatas", "embeddings"],
)

print("=" * 60)
print("CHROMADB RECORD INSPECTION")
print("=" * 60)

for i, chunk_id in enumerate(results["ids"]):
    print(f"\nRecord {i + 1}")
    print("-" * 40)

    print("ID:", chunk_id)
    print("Document:", results["documents"][i][:200])
    print("Metadata:", results["metadatas"][i])

    embedding = results["embeddings"][i]

    print("Embedding shape:", embedding.shape)
    print("Embedding data type:", embedding.dtype)
