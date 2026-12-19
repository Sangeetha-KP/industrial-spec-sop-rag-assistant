"""
Text Splitter

Divides processed documents into smaller text chunks
while preserving source metadata and a small text overlap.
"""

from copy import deepcopy


# --------------------------------------------------
# 1. Default chunking settings
# --------------------------------------------------

DEFAULT_CHUNK_SIZE = 1000

DEFAULT_CHUNK_OVERLAP = 150


# --------------------------------------------------
# 2. Split one text into smaller chunks
# --------------------------------------------------

def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """
    Split a long text into smaller overlapping chunks.

    Args:
        text: Original text to split.
        chunk_size: Maximum characters in each chunk.
        chunk_overlap: Characters repeated between chunks.

    Returns:
        A list of text chunks.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    text = text.strip()

    if not text:
        return []

    # Short documents do not need splitting
    if len(text) <= chunk_size:
        return [text]

    chunks = []

    start = 0
    text_length = len(text)

    while start < text_length:

        # Find the maximum end position
        end = min(start + chunk_size, text_length)

        # Avoid breaking a word or sentence unnecessarily
        if end < text_length:

            minimum_boundary = start + int(chunk_size * 0.70)

            boundary_options = [
                text.rfind("\n\n", minimum_boundary, end),
                text.rfind("\n", minimum_boundary, end),
                text.rfind(". ", minimum_boundary, end),
                text.rfind(" ", minimum_boundary, end),
            ]

            # Select the latest valid boundary
            valid_boundaries = [
                boundary for boundary in boundary_options
                if boundary != -1
            ]

            if valid_boundaries:
                end = max(valid_boundaries)

                # Include the boundary characters
                if text[end:end + 2] == ". ":
                    end += 2
                elif text[end:end + 2] == "\n\n":
                    end += 2
                else:
                    end += 1

        # Extract the current chunk
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Stop when the entire text has been processed
        if end >= text_length:
            break

        # Move forward while keeping the overlap
        next_start = end - chunk_overlap

        # Prevent an infinite loop
        if next_start <= start:
            next_start = start + 1

        start = next_start

    return chunks


# --------------------------------------------------
# 3. Split a collection of documents
# --------------------------------------------------

def chunk_documents(
    documents: list[dict],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict]:
    """
    Split multiple documents and preserve their metadata.

    Args:
        documents: List of dictionaries with text and metadata.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlapping characters between chunks.

    Returns:
        A list of chunk dictionaries with updated metadata.
    """

    all_chunks = []

    for document_index, document in enumerate(documents):

        # Validate the document structure
        if "text" not in document:
            raise ValueError(
                f"Document {document_index} has no text field."
            )

        if "metadata" not in document:
            raise ValueError(
                f"Document {document_index} has no metadata field."
            )

        original_text = document["text"]

        original_metadata = document["metadata"]

        # Split the document text
        text_chunks = split_text(
            original_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        total_chunks = len(text_chunks)

        # Create a new document for every chunk
        for chunk_index, chunk in enumerate(
            text_chunks,
            start=1
        ):

            # Copy original metadata
            metadata = deepcopy(original_metadata)

            source = metadata.get("source", "unknown")

            # Build a unique chunk identifier
            record_id = (
                metadata.get("page_number")
                or metadata.get("row_number")
                or document_index + 1
            )

            metadata.update({
                "chunk_id": (
                    f"{source}:{record_id}:{chunk_index}"
                ),
                "chunk_index": chunk_index,
                "total_chunks": total_chunks,
            })

            all_chunks.append({
                "text": chunk,
                "metadata": metadata,
            })

    return all_chunks