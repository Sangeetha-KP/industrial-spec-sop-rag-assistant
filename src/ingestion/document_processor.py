"""
Document Processor

Combines documents extracted from CSV and PDF files,
then saves them in JSONL format for future RAG processing.
"""

import json
from pathlib import Path

from src.config import PROCESSED_DIR

from src.ingestion.csv_loader import load_equipment_specs
from src.ingestion.pdf_loader import load_all_pdfs


# --------------------------------------------------
# 1. Combine CSV and PDF documents
# --------------------------------------------------

def combine_documents() -> list[dict]:
    """
    Load CSV and PDF documents and combine them.

    Returns:
        A single list containing all processed documents.
    """

    # Load equipment records from CSV
    csv_documents = load_equipment_specs()

    # Load page documents from all PDFs
    pdf_documents = load_all_pdfs()

    # Combine both collections
    all_documents = csv_documents + pdf_documents

    if not all_documents:
        raise ValueError(
            "No documents were loaded from the knowledge base."
        )

    return all_documents


# --------------------------------------------------
# 2. Save documents in JSONL format
# --------------------------------------------------

def save_documents(
    documents: list[dict],
    output_path: str | Path = (
        PROCESSED_DIR / "processed_documents.jsonl"
    ),
) -> Path:
    """
    Save processed documents into a JSONL file.

    Args:
        documents: List of text and metadata dictionaries.
        output_path: Destination JSONL file path.

    Returns:
        Path to the saved file.
    """

    output_path = Path(output_path)

    # Create the destination folder if necessary
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write one JSON object per line
    with output_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for document in documents:
            json_line = json.dumps(
                document,
                ensure_ascii=False
            )

            file.write(json_line + "\n")

    return output_path


# --------------------------------------------------
# 3. Run the complete document processing workflow
# --------------------------------------------------

def process_and_save_documents() -> list[dict]:
    """
    Load, combine and save all knowledge-base documents.

    Returns:
        The combined list of processed documents.
    """

    # Combine CSV and PDF documents
    documents = combine_documents()

    # Save the combined collection
    output_path = save_documents(documents)

    print("Document processing completed successfully!")
    print(f"Total documents: {len(documents)}")
    print(f"Saved file: {output_path}")

    return documents