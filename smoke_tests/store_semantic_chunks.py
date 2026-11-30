
from src.ingestion.chunk_store import load_chunks
from src.vector_store.chroma_store import add_chunks, get_chroma_collection


CHUNK_FILE = (
    "data/processed/chunks/"
    "005_LinearRegression_semantic.jsonl"
)

# Load previously saved semantic chunks
chunks = load_chunks(CHUNK_FILE)

print("Chunks loaded:", len(chunks))

# Store them in ChromaDB
add_chunks(chunks)

# Verify
collection = get_chroma_collection()

print("Records stored:", collection.count())
