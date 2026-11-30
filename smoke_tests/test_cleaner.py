from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.document_cleaner import clean_text

pdf_path = "docs/005_LinearRegression_BJ_S_1.pdf"

pages = parse_pdf(pdf_path)

for page in pages[:3]:
    raw_text = page["content"]
    cleaned_text = clean_text(raw_text)

    print(f"\n{'=' * 60}")
    print(f"PAGE {page['page_number']}")
    print(f"{'=' * 60}")

    print("\nRAW TEXT:")
    print(raw_text[:500])

    print("\nCLEANED TEXT:")
    print(cleaned_text[:500])