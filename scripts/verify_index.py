from pathlib import Path

from src.indexing.manifest_store import load_manifest
from src.indexing.index_manager import load_active_corpus_chunks
from src.vector_store.chroma_store import get_chroma_collection
from src.retrieval.bm25_retriever import build_bm25_index
from src.retrieval.hybrid_retriever import search_hybrid


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "manifest.json"
)

CHUNKS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chunks"
)


def main():
    manifest = load_manifest(MANIFEST_PATH)

    chunks = load_active_corpus_chunks(
        manifest,
        CHUNKS_DIRECTORY,
    )

    collection = get_chroma_collection()

    expected_chunks = sum(
        record.chunk_count
        for record in manifest.values()
    )

    print("DOCUMENTS:", len(manifest))
    print("CHUNKS IN MANIFEST:", expected_chunks)
    print("CHUNKS ON DISK:", len(chunks))
    print("VECTORS IN CHROMA:", collection.count())

    assert len(manifest) > 0
    assert len(chunks) == expected_chunks
    assert collection.count() == len(chunks)

    print("\nStorage consistency: PASSED")

    bm25_index = build_bm25_index(chunks)

    results = search_hybrid(
        query="What is regression?",
        chunks=chunks,
        bm25_index=bm25_index,
        n_results=5,
    )

    assert results, "Hybrid retrieval returned no results."

    print("\nHYBRID RETRIEVAL RESULTS")
    print("-" * 60)

    for result in results:
        print(
            f"Document: {result['metadata']['document_name']}"
        )
        print(
            f"Page: {result['metadata']['page_number']}"
        )
        print(f"RRF score: {result['rrf_score']:.4f}")
        print(f"Content: {result['content'][:200]}")
        print("-" * 60)

    print("\nHybrid retrieval: PASSED")


if __name__ == "__main__":
    main()