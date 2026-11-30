
import numpy as np
import pytest

from src.vector_store import chroma_store
from src.ingestion.schemas import ChunkRecord


class FakeCollection:
    def __init__(self):
        self.deleted_ids = []
        self.upserted_metadata = None

    def count(self):
        return 3

    def query(self, **kwargs):
        return {
            "ids": [["chunk-1", "chunk-2", "chunk-3"]],
            "documents": [[
                "Regression definition",
                "Linear regression explanation",
                "Unrelated content",
            ]],
            "metadatas": [[
                {"document_id": "doc-A", "page_number": 1},
                {"document_id": "doc-A", "page_number": 2},
                {"document_id": "doc-B", "page_number": 3},
            ]],
            "distances": [[0.2, 0.5, 0.7]],
        }

    def delete(self, where):
        self.deleted_ids.append(where)

    def upsert(self, **kwargs):
        self.upserted_metadata = kwargs["metadatas"]

@pytest.fixture
def mock_collection(monkeypatch):
    collection = FakeCollection()

    monkeypatch.setattr(
        chroma_store,
        "get_chroma_collection",
        lambda *args: collection,
    )

    monkeypatch.setattr(
        chroma_store,
        "generate_embeddings",
        lambda texts: np.zeros(
            (len(texts), 384),
            dtype=np.float32,
        ),
    )

    return collection

def test_threshold_filters_results(mock_collection):
    results = chroma_store.search_chunks(
        "What is regression?",
        min_similarity=0.6,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk-1"


def test_threshold_keeps_equal_similarity(mock_collection):
    results = chroma_store.search_chunks(
        "What is regression?",
        min_similarity=0.5,
    )

    assert len(results) == 2


def test_no_threshold_returns_all_results(mock_collection):
    results = chroma_store.search_chunks(
        "What is regression?",
    )

    assert len(results) == 3


@pytest.mark.parametrize("threshold", [-1.1, 1.1])
def test_invalid_threshold_raises_error(threshold):
    with pytest.raises(ValueError):
        chroma_store.search_chunks(
            "What is regression?",
            min_similarity=threshold,
        )


def test_empty_query_raises_error():
    with pytest.raises(ValueError):
        chroma_store.search_chunks("   ")

def test_delete_document_calls_collection_delete(mock_collection):
    chroma_store.delete_document("doc-A")

    assert mock_collection.deleted_ids == [
        {"document_id": "doc-A"}
    ]


def test_delete_document_rejects_empty_id():
    with pytest.raises(ValueError):
        chroma_store.delete_document("   ")

def test_add_chunks_stores_document_id(mock_collection):
    chunk = ChunkRecord(
        chunk_id="chunk-1",
        document_id="doc-A",
        document_name="book.pdf",
        document_type="pdf",
        page_number=1,
        chunk_index=0,
        content="Regression is a supervised learning task.",
        start_char=0,
        end_char=42,
        metadata={},
    )

    chroma_store.add_chunks([chunk])

    stored_metadata = mock_collection.upserted_metadata[0]

    assert stored_metadata["document_id"] == "doc-A"
    assert stored_metadata["document_name"] == "book.pdf"