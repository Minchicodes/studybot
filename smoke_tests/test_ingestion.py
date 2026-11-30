from pathlib import Path

from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.document_cleaner import clean_text
from src.ingestion.schemas import PageRecord
from src.ingestion.document_store import save_records, load_records


pdf_path = Path("docs/005_LinearRegression_BJ_S_1.pdf")

parsed_pages = parse_pdf(pdf_path)

page_records = []

for page in parsed_pages:
    raw_content = page["content"]

    record = PageRecord(
        document_name=page["document_name"],
        document_type=page["document_type"],
        page_number=page["page_number"],
        raw_content=raw_content,
        cleaned_content=clean_text(raw_content),
        metadata={}
    )

    page_records.append(record)


print(f"Total pages processed: {len(page_records)}")

for record in page_records[:2]:
    print("\n", record.model_dump())

# Save extracted records
output_path = (
    Path("data")
    / "processed"
    / f"{pdf_path.stem}.jsonl"
)

save_records(page_records, output_path)

print(f"\nSaved records to: {output_path}")

# Load them back
loaded_records = load_records(output_path)

print(f"Loaded {len(loaded_records)} records from JSONL")