
import pymupdf

pdf_path = "docs/005_LinearRegression_BJ_S_1.pdf"

with pymupdf.open(pdf_path) as pdf:

    for page_number in [0, 1]:
        page = pdf[page_number]
        page_data = page.get_text("dict")

        print(f"\n{'=' * 60}")
        print(f"PAGE {page_number + 1}")
        print(f"{'=' * 60}")

        for block in page_data["blocks"]:

            if "lines" not in block:
                continue

            for line in block["lines"]:

                for span in line["spans"]:
                    print({
                        "text": span["text"],
                        "font": span["font"],
                        "size": span["size"],
                        "bbox": span["bbox"],
                    })
