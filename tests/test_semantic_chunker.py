import pytest

from src.ingestion.semantic_chunker import split_into_sentences

import numpy as np

from src.ingestion.semantic_chunker import (
    generate_embeddings,
    calculate_similarities,
    detect_breakpoints,
    group_sentences
)


def test_split_into_sentences():
    text = (
        "Regression is a supervised learning technique. "
        "It predicts continuous values. "
        "Linear regression uses a linear function."
    )

    sentences = split_into_sentences(text)

    assert len(sentences) == 3
    assert sentences[0] == "Regression is a supervised learning technique."
    assert sentences[1] == "It predicts continuous values."
    assert sentences[2] == "Linear regression uses a linear function."


def test_empty_text():
    assert split_into_sentences("") == []


def test_whitespace_text():
    assert split_into_sentences("   \n  ") == []


def test_single_sentence():
    text = "Regression predicts continuous values."

    assert split_into_sentences(text) == [text]


def test_generate_embeddings_shape():
    sentences = [
        "Regression predicts continuous values.",
        "Classification predicts discrete categories.",
    ]

    embeddings = generate_embeddings(sentences)

    assert embeddings.shape == (2, 384)


def test_generate_embeddings_empty_input():
    embeddings = generate_embeddings([])

    assert embeddings.shape == (0, 384)


def test_embeddings_are_normalized():
    sentences = [
        "Regression predicts continuous values.",
        "Classification predicts discrete categories.",
    ]

    embeddings = generate_embeddings(sentences)

    norms = np.linalg.norm(embeddings, axis=1)

    assert np.allclose(norms, 1.0)


def test_calculate_similarities():
    embeddings = np.array([
        [1.0, 0.0],
        [0.8, 0.6],
        [0.0, 1.0],
    ])

    similarities = calculate_similarities(embeddings)

    assert len(similarities) == 2
    assert np.isclose(similarities[0], 0.8)
    assert np.isclose(similarities[1], 0.6)


def test_calculate_similarities_with_one_embedding():
    embeddings = np.array([[1.0, 0.0]])

    assert calculate_similarities(embeddings) == []


def test_detect_breakpoints():
    similarities = [0.92, 0.88, 0.31, 0.90, 0.85]

    breakpoints = detect_breakpoints(similarities)

    assert breakpoints == [2]


def test_detect_breakpoints_empty_input():
    assert detect_breakpoints([]) == []


def test_detect_breakpoints_custom_percentile():
    similarities = [0.95, 0.90, 0.20, 0.85, 0.80]

    breakpoints = detect_breakpoints(
        similarities,
        breakpoint_percentile=50,
    )

    assert 2 in breakpoints


def test_detect_breakpoints_invalid_percentile():
    with pytest.raises(ValueError):
        detect_breakpoints(
            [0.9, 0.3],
            breakpoint_percentile=120,
        )

def test_group_sentences_with_semantic_breakpoint():
    sentences = [
        "Regression predicts continuous values.",
        "It uses independent variables.",
        "Classification predicts categories.",
        "It uses class labels.",
    ]

    groups = group_sentences(
        sentences,
        breakpoints=[1],
        chunk_size=500,
    )

    assert groups == [
        [
            "Regression predicts continuous values.",
            "It uses independent variables.",
        ],
        [
            "Classification predicts categories.",
            "It uses class labels.",
        ],
    ]


def test_group_sentences_max_chunk_size():
    sentences = [
        "A" * 20,
        "B" * 20,
        "C" * 20,
    ]

    groups = group_sentences(
        sentences,
        breakpoints=[],
        chunk_size=40,
    )

    assert groups == [
        ["A" * 20],
        ["B" * 20],
        ["C" * 20],
    ]


def test_group_sentences_empty_input():
    assert group_sentences([], []) == []


def test_group_sentences_invalid_chunk_size():
    with pytest.raises(ValueError):
        group_sentences(["Hello."], [], chunk_size=0)


def test_group_sentences_invalid_breakpoint():
    with pytest.raises(ValueError):
        group_sentences(
            ["First sentence.", "Second sentence."],
            breakpoints=[5],
        )


from src.ingestion.semantic_chunker import get_sentence_spans


def test_get_sentence_spans():
    text = (
        "Regression predicts continuous values. "
        "Classification predicts categories."
    )

    spans = get_sentence_spans(text)

    assert len(spans) == 2

    first_start, first_end = spans[0]
    second_start, second_end = spans[1]

    assert text[first_start:first_end] == (
        "Regression predicts continuous values."
    )

    assert text[second_start:second_end] == (
        "Classification predicts categories."
    )


def test_sentence_spans_preserve_original_positions():
    text = (
        "First sentence.\n\n"
        "Second sentence."
    )

    spans = get_sentence_spans(text)

    first_start, first_end = spans[0]
    second_start, second_end = spans[1]

    assert first_start == 0
    assert text[first_start:first_end] == "First sentence."
    assert text[second_start:second_end] == "Second sentence."

    # The original paragraph separator remains in the source text.
    assert text[first_end:second_start] == "\n\n"


def test_get_sentence_spans_empty_text():
    assert get_sentence_spans("") == []
    assert get_sentence_spans("   \n ") == []

from src.ingestion.schemas import PageRecord
from src.ingestion.semantic_chunker import semantic_chunk_page


def test_semantic_chunk_page_returns_chunk_records():
    page = PageRecord(
        document_name="test.pdf",
        document_id="test-document-id",
        document_type="pdf",
        page_number=1,
        raw_content="Regression predicts continuous values. Classification predicts categories.",
        cleaned_content="Regression predicts continuous values. Classification predicts categories.",
        metadata={},
    )

    chunks = semantic_chunk_page(page, chunk_size=500)

    assert len(chunks) >= 1
    assert all(chunk.document_name == "test.pdf" for chunk in chunks)
    assert all(chunk.page_number == 1 for chunk in chunks)
    assert all(chunk.document_id == page.document_id for chunk in chunks)


def test_semantic_chunk_page_empty_content():
    page = PageRecord(
        document_name="empty.pdf",
        document_id="test-document-id",
        document_type="pdf",
        page_number=1,
        raw_content="",
        cleaned_content="",
        metadata={},
    )

    assert semantic_chunk_page(page) == []


def test_semantic_chunk_page_preserves_source_text():
    original_text = (
        "Regression predicts continuous values. "
        "Classification predicts categories."
    )

    page = PageRecord(
        document_name="test.pdf",
        document_id="test-document-id",
        document_type="pdf",
        page_number=1,
        raw_content=original_text,
        cleaned_content=original_text,
        metadata={},
    )

    chunks = semantic_chunk_page(page, chunk_size=500)

    reconstructed_text = "".join(
        chunk.content for chunk in chunks
    )

    assert reconstructed_text == original_text


from src.ingestion.semantic_chunker import split_source_range


def test_split_source_range_respects_maximum_size():
    ranges = split_source_range(0, 1100, 500)

    assert ranges == [
        (0, 500),
        (500, 1000),
        (1000, 1100),
    ]


def test_split_source_range_preserves_continuity():
    ranges = split_source_range(10, 1010, 300)

    assert ranges[0][0] == 10
    assert ranges[-1][1] == 1010

    for current, following in zip(ranges, ranges[1:]):
        assert current[1] == following[0]


def test_semantic_chunks_respect_maximum_size():
    text = (
        "Regression predicts continuous values. "
        "Classification predicts categories. "
        * 20
    )

    page = PageRecord(
        document_name="test.pdf",
        document_id="test-document-id",
        document_type="pdf",
        page_number=1,
        raw_content=text,
        cleaned_content=text,
        metadata={},
    )

    chunks = semantic_chunk_page(page, chunk_size=100)

    assert all(len(chunk.content) <= 100 for chunk in chunks)
    assert "".join(chunk.content for chunk in chunks) == text

from src.ingestion.semantic_chunker import build_semantic_ranges


def test_build_semantic_ranges_uses_actual_source_offsets():
    text = "First sentence.\n\nSecond sentence."

    spans = [
        (0, 15),
        (17, 34),
    ]

    ranges = build_semantic_ranges(
        text=text,
        spans=spans,
        breakpoints=[],
        chunk_size=30,
    )

    assert ranges == [
        (0, 15),
        (15, len(text)),
    ]

from src.ingestion.semantic_chunker import split_oversized_range


def test_oversized_range_splits_at_word_boundaries():
    text = "Regression predicts continuous values."

    ranges = split_oversized_range(
        text,
        0,
        len(text),
        15,
    )

    chunks = [
        text[start:end]
        for start, end in ranges
    ]

    assert all(len(chunk) <= 15 for chunk in chunks)
    assert "".join(chunks) == text

    # Each boundary should occur after whitespace.
    for chunk in chunks[:-1]:
        assert chunk[-1].isspace()

def test_semantic_chunk_page_preserves_paragraph_breaks():
    text = (
        "Regression predicts continuous values.\n\n"
        "Classification predicts categories.\n\n"
        "Linear regression uses a linear function."
    )

    page = PageRecord(
        document_name="test.pdf",
        document_id="test-document-id",
        document_type="pdf",
        page_number=1,
        raw_content=text,
        cleaned_content=text,
        metadata={},
    )

    chunks = semantic_chunk_page(
        page,
        chunk_size=50,
    )

    reconstructed = "".join(
        chunk.content for chunk in chunks
    )

    assert reconstructed == text
    assert all(len(chunk.content) <= 50 for chunk in chunks)

def test_oversized_word_uses_character_fallback():
    text = "A" * 25

    ranges = split_oversized_range(
        text,
        0,
        len(text),
        10,
    )

    chunks = [
        text[start:end]
        for start, end in ranges
    ]

    assert chunks == [
        "A" * 10,
        "A" * 10,
        "A" * 5,
    ]

    assert "".join(chunks) == text

def test_build_semantic_ranges_rejects_invalid_breakpoint():
    text = "First sentence. Second sentence."

    spans = [
        (0, 15),
        (16, len(text)),
    ]

    with pytest.raises(ValueError):
        build_semantic_ranges(
            text=text,
            spans=spans,
            breakpoints=[5],
            chunk_size=500,
        )
