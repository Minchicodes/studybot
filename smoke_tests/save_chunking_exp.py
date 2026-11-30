
from pathlib import Path

from src.ingestion.document_store import load_records
from src.ingestion.chunk_store import save_chunks, load_chunks

from src.ingestion.chunker import chunk_page
from src.ingestion.recursive_chunker import recursive_chunk_page
from src.ingestion.semantic_chunker import semantic_chunk_page


# 1. Load previously processed document records
input_path = Path(
    "data/processed/documents/005_LinearRegression_BJ_S_1.jsonl"
)

pages = load_records(input_path)

print(f"Loaded {len(pages)} pages")


# 2. Generate fixed-size chunks
fixed_chunks = [
    chunk
    for page in pages
    for chunk in chunk_page(
        page,
        chunk_size=500,
        chunk_overlap=0,
    )
]


# 3. Generate recursive chunks
recursive_chunks = [
    chunk
    for page in pages
    for chunk in recursive_chunk_page(
        page,
        chunk_size=500,
    )
]


# 4. Generate semantic chunks
semantic_chunks = [
    chunk
    for page in pages
    for chunk in semantic_chunk_page(
        page,
        chunk_size=500,
        breakpoint_percentile=25,
    )
]


# 5. Save each strategy separately
output_dir = Path("data/processed/chunks")

save_chunks(
    fixed_chunks,
    output_dir / "005_LinearRegression_fixed.jsonl",
)

save_chunks(
    recursive_chunks,
    output_dir / "005_LinearRegression_recursive.jsonl",
)

save_chunks(
    semantic_chunks,
    output_dir / "005_LinearRegression_semantic.jsonl",
)


# 6. Reload and verify saved records
experiments = {
    "Fixed-size": "005_LinearRegression_fixed.jsonl",
    "Recursive": "005_LinearRegression_recursive.jsonl",
    "Semantic": "005_LinearRegression_semantic.jsonl",
}

print("\nCHUNK PERSISTENCE SUMMARY")
print("=" * 45)

for strategy, filename in experiments.items():
    saved_chunks = load_chunks(output_dir / filename)

    print(
        f"{strategy}: "
        f"{len(saved_chunks)} chunks saved and reloaded"
    )
