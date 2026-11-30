
import pytest

from src.ingestion.chunk_store import load_chunks, save_chunks
from src.ingestion.schemas import ChunkRecord


@pytest.fixture
def sample_chunks():
    return [
        ChunkRecord(
            chunk_id="linear_regression:page-1:chunk-0",
            document_name="linear_regression.pdf",
            document_type="pdf",
            page_number=1,
            chunk_index=0,
            content="Linear regression predicts continuous values.",
            start_char=0,
            end_char=47,
            metadata={
                "chunking_strategy": "fixed_size",
                "chunk_size": 500,
            },
        ),
        ChunkRecord(
            chunk_id="linear_regression:page-1:chunk-1",
            document_name="linear_regression.pdf",
            document_type="pdf",
            page_number=1,
            chunk_index=1,
            content="It models the relationship between variables.",
            start_char=47,
            end_char=94,
            metadata={
                "chunking_strategy": "fixed_size",
                "chunk_size": 500,
            },
        ),
    ]


def test_save_chunks_creates_file(tmp_path, sample_chunks):
    output_path = tmp_path / "chunks" / "test.jsonl"

    save_chunks(sample_chunks, output_path)

    assert output_path.exists()


def test_save_and_load_chunks_round_trip(tmp_path, sample_chunks):
    output_path = tmp_path / "chunks.jsonl"

    save_chunks(sample_chunks, output_path)
    loaded_chunks = load_chunks(output_path)

    assert loaded_chunks == sample_chunks


def test_load_chunks_preserves_metadata(tmp_path, sample_chunks):
    output_path = tmp_path / "chunks.jsonl"

    save_chunks(sample_chunks, output_path)
    loaded_chunks = load_chunks(output_path)

    assert loaded_chunks[0].metadata == {
        "chunking_strategy": "fixed_size",
        "chunk_size": 500,
    }


def test_load_chunks_skips_blank_lines(tmp_path, sample_chunks):
    output_path = tmp_path / "chunks.jsonl"

    save_chunks(sample_chunks, output_path)

    with output_path.open("a", encoding="utf-8") as file:
        file.write("\n")

    loaded_chunks = load_chunks(output_path)

    assert len(loaded_chunks) == 2


def test_load_chunks_raises_for_missing_file(tmp_path):
    input_path = tmp_path / "missing.jsonl"

    with pytest.raises(FileNotFoundError):
        load_chunks(input_path)


def test_load_chunks_raises_for_invalid_record(tmp_path):
    input_path = tmp_path / "invalid.jsonl"
    input_path.write_text(
        '{"chunk_id": "invalid", "content": "missing required fields"}\n',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 1"):
        load_chunks(input_path)
