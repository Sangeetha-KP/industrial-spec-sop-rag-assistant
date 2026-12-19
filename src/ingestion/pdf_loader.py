"""
PDF Loader

Reads PDF documents page by page and extracts their text
using PyMuPDF.

Each page becomes a separate document with metadata.
"""

from pathlib import Path

import fitz

from src.config import MANUALS_DIR


# --------------------------------------------------
# 1. Load one PDF file
# --------------------------------------------------

def load_pdf_documents(
    pdf_path: str | Path
) -> list[dict]:
    """
    Extract text from every page of one PDF.

    Args:
        pdf_path: Location of the PDF file.

    Returns:
        A list of dictionaries containing page text
        and metadata.
    """

    pdf_path = Path(pdf_path)

    # Check whether the PDF exists
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # Check whether the file has a PDF extension
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(
            f"Expected a PDF file, received: {pdf_path.name}"
        )

    documents = []

    # Open the PDF
    with fitz.open(pdf_path) as pdf:

        total_pages = len(pdf)

        # Read each page separately
        for page_index, page in enumerate(pdf):

            # Extract text from the current page
            page_text = page.get_text("text").strip()

            # Skip pages with no extractable text
            if not page_text:
                continue

            # Create metadata for this page
            metadata = {
                "source": pdf_path.name,
                "page_number": page_index + 1,
                "total_pages": total_pages,
                "document_type": "pdf_manual",
            }

            # Create the document
            document = {
                "text": page_text,
                "metadata": metadata,
            }

            documents.append(document)

    return documents


# --------------------------------------------------
# 2. Load all PDFs from the manuals folder
# --------------------------------------------------

def load_all_pdfs(
    directory: str | Path = MANUALS_DIR
) -> list[dict]:
    """
    Load every PDF inside the manuals directory.

    Args:
        directory: Folder containing PDF manuals.

    Returns:
        A combined list of page documents from all PDFs.
    """

    directory = Path(directory)

    # Check whether the directory exists
    if not directory.exists():
        raise FileNotFoundError(
            f"Manuals directory not found: {directory}"
        )

    # Find all PDF files
    pdf_files = sorted(directory.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDF files found in: {directory}"
        )

    all_documents = []

    # Process each PDF
    for pdf_file in pdf_files:

        documents = load_pdf_documents(pdf_file)

        all_documents.extend(documents)

    return all_documents