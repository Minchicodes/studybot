from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

from src.ingestion.batch_loader import discover_documents
from src.ingestion.chunk_store import load_chunks
from src.ingestion.document_identity import (
    calculate_file_hash,
    generate_document_id,
)
from src.ingestion.schemas import ChunkRecord, ManifestRecord
from src.indexing.chunk_storage import (
    get_chunk_file_path,
    load_document_chunks,
    save_document_chunks,
)
from src.indexing.document_processor import (
        process_document,
)
from src.indexing.models import DocumentCandidate
from src.indexing.manifest_store import (
    load_manifest,
    save_manifest,
)
from src.retrieval.bm25_retriever import build_bm25_index
from src.vector_store.chroma_store import (
    add_chunks,
    delete_document,
    delete_stale_document_chunks,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MANIFEST_PATH = (
    PROJECT_ROOT / "data" / "processed" / "manifest.json"
)


@dataclass
class CorpusSyncPlan:
    """Classification of documents during corpus synchronization."""

    new_documents: list[DocumentCandidate] = field(default_factory=list)
    modified_documents: list[DocumentCandidate] = field(default_factory=list)
    unchanged_documents: list[DocumentCandidate] = field(default_factory=list)
    deleted_documents: list[ManifestRecord] = field(default_factory=list)
    failed_files: list[tuple[Path, str]] = field(default_factory=list)


@dataclass
class CorpusSyncResult:
    """Summary and active retrieval data after synchronization."""

    plan: CorpusSyncPlan
    processed_count: int
    deleted_count: int
    failed_files: list[tuple[Path, str]]
    active_chunks: list[ChunkRecord]
    bm25_index: BM25Okapi | None


def plan_corpus_sync(
    corpus_directory: str | Path,
    manifest: dict[str, ManifestRecord],
) -> CorpusSyncPlan:
    """Compare the current corpus against the existing manifest."""

    root = Path(corpus_directory).expanduser().resolve()
    discovered_files = discover_documents(root)

    plan = CorpusSyncPlan()
    discovered_document_ids = set()

    for file_path in discovered_files:
        try:
            document_id = generate_document_id(
                file_path=file_path,
                root_directory=root,
            )

            # Do not classify an unreadable existing file as deleted.
            discovered_document_ids.add(document_id)

            file_hash = calculate_file_hash(file_path)

            candidate = DocumentCandidate(
                file_path=file_path,
                document_id=document_id,
                file_hash=file_hash,
            )

            existing_record = manifest.get(document_id)

            if existing_record is None:
                plan.new_documents.append(candidate)

            elif existing_record.file_hash == file_hash:
                plan.unchanged_documents.append(candidate)

            else:
                plan.modified_documents.append(candidate)

        except Exception as exc:
            plan.failed_files.append((file_path, str(exc)))

    for document_id, record in manifest.items():
        if document_id not in discovered_document_ids:
            plan.deleted_documents.append(record)

    return plan


def _get_document_type(file_path: Path) -> str:
    """Convert a supported file extension to the schema document type."""

    extension = file_path.suffix.lower()

    document_types = {
        ".pdf": "pdf",
        ".pptx": "pptx",
        ".txt": "txt",
    }

    try:
        return document_types[extension]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported document extension: {extension}"
        ) from exc


def _index_candidate(
    candidate: DocumentCandidate,
    corpus_directory: Path,
    chunks_directory: Path,
    manifest: dict[str, ManifestRecord],
    collection_name: str,
    chunk_size: int,
    breakpoint_percentile: int,
) -> None:
    """Process and index one new or modified document."""

    processed = process_document(
        candidate=candidate,
        corpus_directory=corpus_directory,
        chunk_size=chunk_size,
        breakpoint_percentile=breakpoint_percentile,
    )

    chunks = processed.chunks

    # Validate that the processor returned chunks for this document.
    if any(
        chunk.document_id != candidate.document_id
        for chunk in chunks
    ):
        raise ValueError(
            f"Document ID mismatch while processing "
            f"{candidate.file_path}"
        )

    # Upsert new chunks first. Existing matching IDs are replaced.
    add_chunks(
        chunks,
        collection_name=collection_name,
    )

    # Remove obsolete chunk IDs only after the upsert succeeds.
    active_chunk_ids = {chunk.chunk_id for chunk in chunks}

    delete_stale_document_chunks(
        document_id=candidate.document_id,
        active_chunk_ids=active_chunk_ids,
        collection_name=collection_name,
    )

    # Persist the newly indexed chunks.
    save_document_chunks(
        document_id=candidate.document_id,
        chunks=chunks,
        chunks_directory=chunks_directory,
    )

    relative_path = candidate.file_path.relative_to(
        corpus_directory
    ).as_posix()

    manifest[candidate.document_id] = ManifestRecord(
        document_id=candidate.document_id,
        document_name=candidate.file_path.name,
        relative_path=relative_path,
        file_hash=candidate.file_hash,
        document_type=_get_document_type(candidate.file_path),
        chunk_count=len(chunks),
    )


def _remove_deleted_document(
    record: ManifestRecord,
    chunks_directory: Path,
    collection_name: str,
) -> None:
    """Remove a deleted document from ChromaDB and disk."""

    delete_document(
        document_id=record.document_id,
        collection_name=collection_name,
    )

    chunk_file = get_chunk_file_path(
        record.document_id,
        chunks_directory,
    )

    if chunk_file.exists():
        chunk_file.unlink()


def load_active_corpus_chunks(
    manifest: dict[str, ManifestRecord],
    chunks_directory: str | Path,
) -> list[ChunkRecord]:
    """Load all chunks belonging to documents in the active manifest."""

    all_chunks = []

    for document_id in sorted(manifest):
        document_chunks = load_document_chunks(
            document_id=document_id,
            chunks_directory=chunks_directory,
        )

        all_chunks.extend(document_chunks)

    return all_chunks


def synchronize_corpus(
    corpus_directory: str | Path,
    manifest_path: str | Path = DEFAULT_MANIFEST_PATH,
    chunks_directory: str | Path | None = None,
    collection_name: str = "studybot_semantic_v2",
    chunk_size: int = 500,
    breakpoint_percentile: int = 25,
) -> CorpusSyncResult:
    """
    Synchronize the document corpus with ChromaDB and disk storage.

    Detects new, modified, unchanged, and deleted documents.
    Rebuilds the unified BM25 index from the active chunk files.
    """

    root = Path(corpus_directory).expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(
            f"Corpus directory not found: {root}"
        )

    if chunks_directory is None:
        chunks_directory = (
            PROJECT_ROOT / "data" / "processed" / "chunks"
        )

    chunks_directory = Path(chunks_directory).expanduser()

    # 1. Load the existing manifest.
    manifest = load_manifest(manifest_path)

    # 2. Determine what changed.
    plan = plan_corpus_sync(root, manifest)

    failed_files = list(plan.failed_files)
    processed_count = 0
    deleted_count = 0

    # 3. Process new documents.
    for candidate in plan.new_documents:
        try:
            _index_candidate(
                candidate=candidate,
                corpus_directory=root,
                chunks_directory=chunks_directory,
                manifest=manifest,
                collection_name=collection_name,
                chunk_size=chunk_size,
                breakpoint_percentile=breakpoint_percentile,
            )
            processed_count += 1

        except Exception as exc:
            failed_files.append((candidate.file_path, str(exc)))

    # 4. Process modified documents.
    for candidate in plan.modified_documents:
        try:
            _index_candidate(
                candidate=candidate,
                corpus_directory=root,
                chunks_directory=chunks_directory,
                manifest=manifest,
                collection_name=collection_name,
                chunk_size=chunk_size,
                breakpoint_percentile=breakpoint_percentile,
            )
            processed_count += 1

        except Exception as exc:
            failed_files.append((candidate.file_path, str(exc)))

    # 5. Remove deleted documents.
    if failed_files:
        print(
            "\nWARNING: Document indexing failures detected. "
            "Skipping deletions to protect the existing corpus."
        )

    else:
        for record in plan.deleted_documents:
            try:
                _remove_deleted_document(
                    record=record,
                    chunks_directory=chunks_directory,
                    collection_name=collection_name,
                )

                manifest.pop(record.document_id, None)
                deleted_count += 1

            except Exception as exc:
                failed_files.append(
                    (Path(record.relative_path), str(exc))
                )

    # 6. Persist the updated manifest.
    save_manifest(manifest, manifest_path)

    # 7. Rebuild the active unified chunk corpus.
    active_chunks = load_active_corpus_chunks(
        manifest=manifest,
        chunks_directory=chunks_directory,
    )

    # 8. Rebuild BM25 from every active document.
    bm25_index = (
        build_bm25_index(active_chunks)
        if active_chunks
        else None
    )

    return CorpusSyncResult(
        plan=plan,
        processed_count=processed_count,
        deleted_count=deleted_count,
        failed_files=failed_files,
        active_chunks=active_chunks,
        bm25_index=bm25_index,
    )