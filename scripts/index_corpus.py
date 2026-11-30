from pathlib import Path

from src.indexing.index_manager import synchronize_corpus


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORPUS_DIRECTORY = PROJECT_ROOT / "data" / "raw" / "pdfs"


def main():
    print("=" * 70)
    print("STUDYBOT — CORPUS INDEXING")
    print("=" * 70)

    result = synchronize_corpus(
        corpus_directory=CORPUS_DIRECTORY,
    )

    plan = result.plan

    print("\nCHANGE DETECTION")
    print("-" * 70)
    print(f"New documents       : {len(plan.new_documents)}")
    print(f"Modified documents  : {len(plan.modified_documents)}")
    print(f"Unchanged documents : {len(plan.unchanged_documents)}")
    print(f"Deleted documents   : {len(plan.deleted_documents)}")

    print("\nINDEXING SUMMARY")
    print("-" * 70)
    print(f"Successfully processed : {result.processed_count}")
    print(f"Successfully deleted   : {result.deleted_count}")
    print(f"Active chunks          : {len(result.active_chunks)}")
    print(f"Indexing failures      : {len(result.failed_files)}")

    if result.failed_files:
        print("\nFAILED FILES")
        print("-" * 70)

        for file_path, error in result.failed_files:
            print(f"\nFile: {file_path}")
            print(f"Error: {error}")

    print("\n" + "=" * 70)
    print("CORPUS INDEXING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()