
from collections import Counter

from src.ingestion.document_store import load_records
from src.ingestion.chunker import chunk_page
from src.ingestion.recursive_chunker import recursive_chunk_page
from src.ingestion.semantic_chunker import semantic_chunk_page



# Load the page records created in Milestone 1
input_path = "data/processed/documents/005_LinearRegression_BJ_S_1.jsonl"
print("Starting chunking experiment...")

pages = load_records(input_path)
print(f"Loaded {len(pages)} pages")

all_chunks = []

# Apply fixed-size chunking to every page
print("Starting chunk generation...")
for page in pages:
    chunks = semantic_chunk_page(
    page,
    chunk_size=500,
    breakpoint_percentile=25,
)
    all_chunks.extend(chunks)
print(f"Generated {len(all_chunks)} chunks")

#temp test
# page_2_chunks = [chunk for chunk in all_chunks
#     if chunk.page_number == 2
# ]

# for chunk in page_2_chunks:
#     print(f"\nChunk {chunk.chunk_index}")
#     print(f"Range: {chunk.start_char}-{chunk.end_char}")
#     print(chunk.content)

# Overall statistics
print("=" * 60)
print("CHUNKING SUMMARY")
print("=" * 60)

print(f"Total pages: {len(pages)}")
print(f"Total chunks: {len(all_chunks)}")

chunks_per_page = Counter(
    chunk.page_number for chunk in all_chunks
)

for page_number in sorted(chunks_per_page):
    print(
        f"Page {page_number}: "
        f"{chunks_per_page[page_number]} chunks"
    )

# Inspect the first 10 chunks
print("\n" + "=" * 60)
print("CHUNK INSPECTION")
print("=" * 60)

for chunk in all_chunks[:10]:
    print(f"\nChunk ID: {chunk.chunk_id}")
    print(f"Page: {chunk.page_number}")
    print(f"Chunk index: {chunk.chunk_index}")
    print(
        f"Character range: "
        f"{chunk.start_char}-{chunk.end_char}"
    )
    print(f"Length: {len(chunk.content)}")
    print("-" * 60)
    print(chunk.content)
    print("-" * 60)

