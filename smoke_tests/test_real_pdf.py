from src.ingestion.pdf_parser import parse_pdf

documents = parse_pdf(
    "docs/005_LinearRegression_BJ_S_1.pdf"
)

print("Total pages extracted:", len(documents))

for page in documents[:3]:
    print("\nPage:", page["page_number"])
    print("Characters:", len(page["content"]))
    print("Preview:", page["content"][:300])