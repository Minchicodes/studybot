from pathlib import Path

from src.indexing.index_manager import (
    load_active_corpus_chunks,
)
from src.indexing.manifest_store import load_manifest
from src.retrieval.bm25_retriever import build_bm25_index
from src.rag_pipeline import answer_question


PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "manifest.json"
)

CHUNKS_DIRECTORY = (
    PROJECT_ROOT / "data" / "processed" / "chunks"
)


def load_studybot():
    """Load all active chunks and build the unified BM25 index."""

    manifest = load_manifest(MANIFEST_PATH)

    chunks = load_active_corpus_chunks(
        manifest=manifest,
        chunks_directory=CHUNKS_DIRECTORY,
    )

    if not chunks:
        raise RuntimeError(
            "No indexed documents found. "
            "Run scripts.index_corpus first."
        )

    bm25_index = build_bm25_index(chunks)

    return chunks, bm25_index


def main():
    print("=" * 70)
    print("STUDYBOT — RAG ASSISTANT")
    print("=" * 70)

    chunks, bm25_index = load_studybot()

    print(f"\nLoaded chunks: {len(chunks)}")
    print("StudyBot is ready.")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nYour question: ").strip()

        if query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break

        if not query:
            continue

        result = answer_question(
            query=query,
            chunks=chunks,
            bm25_index=bm25_index,
        )

        print("\n" + "=" * 70)
        print("STUDYBOT ANSWER")
        print("=" * 70)

        print(result["answer"])

        print("\n" + "=" * 70)
        print("SOURCES")
        print("=" * 70)

        for source in result["sources"]:
            print(
                f"- {source['document_name']} "
                f"| Page {source['page_number']}"
            )

        print("\n" + "=" * 70)
        print("RETRIEVAL DEBUG")
        print("=" * 70)

        for chunk in result["retrieved_chunks"]:
            print(f"\nRank: {chunk['rerank_rank']}")
            print(f"Document: {chunk['metadata']['document_name']}")
            print(f"Page: {chunk['metadata']['page_number']}")
            print(
                f"Reranker score: "
                f"{chunk['reranker_score']:.4f}"
            )
            print(f"Content:\n{chunk['content'][:500]}")
            print("-" * 50)


if __name__ == "__main__":
    main()