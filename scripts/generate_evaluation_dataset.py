
from pathlib import Path

from src.indexing.index_manager import (
    DEFAULT_MANIFEST_PATH,
    load_active_corpus_chunks,
)
from src.indexing.manifest_store import load_manifest
from src.evaluation.dataset_builder import (
    build_candidate_dataset,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHUNKS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chunks"
)

# OUTPUT_PATH = (
#     PROJECT_ROOT
#     / "data"
#     / "evaluation"
#     / "candidates.jsonl"
# )

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "candidates_semantic_pairs.jsonl"
)


def main():

    print("=" * 65)
    print("STUDYBOT — EVALUATION DATASET GENERATION")
    print("=" * 65)

    # 1. Load active document manifest.
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)

    # 2. Load all active corpus chunks.
    chunks = load_active_corpus_chunks(
        manifest=manifest,
        chunks_directory=CHUNKS_DIRECTORY,
    )

    print(f"\nActive documents: {len(manifest)}")
    print(f"Active chunks: {len(chunks)}")

    if not chunks:
        raise RuntimeError(
            "No active chunks found. Verify the corpus index."
        )

    # 3. Generate answerable question candidates.
    candidates = build_candidate_dataset(
        chunks=chunks,
        output_path=OUTPUT_PATH,
        samples_per_document=12,
    )

    print("\nDataset generation finished.")
    print(f"Candidates saved: {len(candidates)}")


if __name__ == "__main__":
    main()
