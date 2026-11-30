
from pathlib import Path

import chromadb

from src.ingestion.schemas import ChunkRecord
from src.embeddings.embedding_generator import generate_embeddings


# Project root: studybot/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Persistent database location
CHROMA_PATH = PROJECT_ROOT / "data" / "vector_store"

# Initial collection
COLLECTION_NAME = "studybot_semantic_v2"


def get_chroma_collection(
    collection_name: str = COLLECTION_NAME,
):
    """
    Create or retrieve a persistent ChromaDB collection.

    Uses cosine distance for vector similarity.
    """
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    return collection



def add_chunks(
    chunks: list[ChunkRecord],
    collection_name: str = COLLECTION_NAME,
    batch_size: int = 500,
) -> None:
    """
    Generate embeddings and store chunks in ChromaDB
    using smaller batches to avoid database batch-size limits.
    """
    if not chunks:
        return

    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")

    # 1. Prepare unique IDs
    ids = [chunk.chunk_id for chunk in chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs found.")

    # 2. Extract chunk text
    texts = [chunk.content for chunk in chunks]

    # 3. Prepare metadata once
    metadatas = []

    for chunk in chunks:
        metadata = {
            "document_name": chunk.document_name,
            "document_id": chunk.document_id,
            "document_type": chunk.document_type,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "start_char": chunk.start_char,
            "end_char": chunk.end_char,
        }

        for key, value in chunk.metadata.items():
            if isinstance(value, (str, int, float, bool)):
                metadata[key] = value

        metadatas.append(metadata)

    # 4. Get ChromaDB collection
    collection = get_chroma_collection(collection_name)

    # 5. Generate embeddings and upsert in batches
    total_chunks = len(chunks)

    for start in range(0, total_chunks, batch_size):

        end = min(start + batch_size, total_chunks)

        batch_texts = texts[start:end]
        batch_ids = ids[start:end]
        batch_metadatas = metadatas[start:end]

        # Generate embeddings only for this batch
        embeddings = generate_embeddings(batch_texts)

        # Store this batch
        collection.upsert(
            ids=batch_ids,
            embeddings=embeddings.tolist(),
            documents=batch_texts,
            metadatas=batch_metadatas,
        )

        print(
            f"ChromaDB indexing: {end}/{total_chunks} chunks"
        )


def delete_document(
    document_id: str,
    collection_name: str = COLLECTION_NAME,
) -> None:
    """
    Delete all chunks belonging to a specific document.
    """
    if not document_id.strip():
        raise ValueError("document_id cannot be empty.")

    collection = get_chroma_collection(collection_name)

    collection.delete(
        where={"document_id": document_id}
    )

def delete_stale_document_chunks(
    document_id: str,
    active_chunk_ids: set[str],
    collection_name: str = COLLECTION_NAME,
) -> None:
    """
    Delete obsolete chunks for a document while preserving
    the chunk IDs in the newly indexed version.
    """
    collection = get_chroma_collection(collection_name)

    existing = collection.get(
        where={"document_id": document_id},
        include=["metadatas"],
    )

    stale_ids = [
        chunk_id
        for chunk_id in existing["ids"]
        if chunk_id not in active_chunk_ids
    ]

    if stale_ids:
        collection.delete(ids=stale_ids)

def search_chunks(
    query: str,
    n_results: int = 5,
    collection_name: str = COLLECTION_NAME,
    min_similarity: float | None = None,
    where: dict | None = None,
) -> list[dict]:
    """
    Search ChromaDB for semantically similar chunks.
    Optionally filter results using a minimum cosine similarity.
    """
    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero.")

    if min_similarity is not None:
        if not -1 <= min_similarity <= 1:
            raise ValueError("min_similarity must be between -1 and 1.")

    collection = get_chroma_collection(collection_name)

    if collection.count() == 0:
        return []

    query_embedding = generate_embeddings([query])

    query_arguments = {
    "query_embeddings": query_embedding.tolist(),
    "n_results": n_results,
    "include": ["documents", "metadatas", "distances"],
}

    if where is not None:
        query_arguments["where"] = where

    results = collection.query(**query_arguments)

    # results = collection.query(
    #     query_embeddings=query_embedding.tolist(),
    #     n_results=n_results,
    #     include=["documents", "metadatas", "distances"],
    # )

    retrieved_chunks = []

    for i, chunk_id in enumerate(results["ids"][0]):
        distance = results["distances"][0][i]
        similarity = 1 - distance

        # Apply similarity threshold
        if (
            min_similarity is not None
            and similarity < min_similarity
        ):
            continue

        retrieved_chunks.append({
            "chunk_id": chunk_id,
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": distance,
            "similarity": similarity,
        })

    return retrieved_chunks

