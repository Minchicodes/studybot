from pathlib import Path

from pptx import Presentation
from pptx.exc import PackageNotFoundError


def parse_ppt(file_path: str | Path) -> list[dict]:
    """
    Extract text from a PowerPoint presentation.

    Returns one record per slide.
    """

    ppt_path = Path(file_path).expanduser()

    if not ppt_path.is_file():
        raise FileNotFoundError(f"PowerPoint file not found: {ppt_path}")

    documents = []

    try:
        presentation = Presentation(ppt_path)

        for slide_number, slide in enumerate(
            presentation.slides, start=1
        ):
            slide_content = []

            for shape in slide.shapes:

                # Extract text from text boxes and placeholders.
                if shape.has_text_frame:
                    text = shape.text_frame.text.strip()

                    if text:
                        slide_content.append(text)

                # Extract text from tables.
                if shape.has_table:
                    for row in shape.table.rows:
                        row_text = [
                            cell.text.strip()
                            for cell in row.cells
                        ]

                        if any(row_text):
                            slide_content.append(" | ".join(row_text))

            content = "\n".join(slide_content)

            documents.append({
                "document_name": ppt_path.name,
                "document_type": "pptx",
                "page_number": slide_number,
                "content": content,
            })

    except PackageNotFoundError as error:
        raise ValueError(
            f"Unable to read PowerPoint file: {ppt_path}"
        ) from error

    return documents