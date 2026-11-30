
from src.ingestion.chunk_store import load_chunks

chunks = load_chunks(
    "data/processed/chunks/005_LinearRegression_semantic.jsonl"
)

for chunk in chunks:
    if chunk.page_number == 2:
        print("\n" + "=" * 70)
        print("CHUNK:", chunk.chunk_id)
        print("START:", chunk.start_char)
        print("END:", chunk.end_char)
        print("=" * 70)
        print(chunk.content)
