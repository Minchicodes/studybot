
import pymupdf

pdf_path = "docs/005_LinearRegression_BJ_S_1.pdf"

with pymupdf.open(pdf_path) as pdf:
    page = pdf[1]  # Page 2

    pix = page.get_pixmap(
        matrix=pymupdf.Matrix(2, 2),
        alpha=False
    )

    pix.save("page_2.png")

print("Page rendered successfully.")
