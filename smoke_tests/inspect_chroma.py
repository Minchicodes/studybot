
from src.vector_store.chroma_store import get_chroma_collection

collection = get_chroma_collection()

print("Collection name:", collection.name)
print("Number of records:", collection.count())
print("ChromaDB connection successful!")
