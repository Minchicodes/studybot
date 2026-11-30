import pymupdf

pdf_path = "docs/005_LinearRegression_BJ_S_1.pdf"

with pymupdf.open(pdf_path) as pdf:

    for page_number in [0, 1]:
        page = pdf[page_number]

        print(f"\n{'=' * 50}")
        print(f"PAGE {page_number + 1}")
        print(f"{'=' * 50}")

        print("\n--- TEXT EXTRACTION ---")
        print(page.get_text("text"))

        print("\n--- TEXT BLOCKS ---")
        blocks = page.get_text("blocks")

        for block in blocks:
            x0, y0, x1, y1, text = block[:5]

            print(f"\nCoordinates: ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f})")
            print("Text:", repr(text))