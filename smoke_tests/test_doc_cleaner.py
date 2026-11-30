from src.ingestion.document_loader import load_document


files = [
    "docs/005_LinearRegression_BJ_S_1.pdf",
    "docs/Team5-Chitale-Dendi-Shetty-Lokanath.pptx",
]

for file_path in files:
    records = load_document(file_path)

    print(f"\n{'=' * 60}")
    print(f"DOCUMENT: {file_path}")
    print(f"{'=' * 60}")

    print(f"Total pages/slides: {len(records)}")

    for record in records[:2]:
        print(f"\nContent unit: {record.page_number}")
        print(f"Type: {record.document_type}")
        print(f"Metadata: {record.metadata}")
        print(f"Content:\n{record.cleaned_content[:500]}")