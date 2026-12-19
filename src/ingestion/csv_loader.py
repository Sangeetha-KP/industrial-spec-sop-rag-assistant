"""
CSV Loader

Reads equipment specifications from a CSV file
and converts every row into a searchable document.
"""

from pathlib import Path

import pandas as pd

from src.config import EQUIPMENT_CSV_PATH


# --------------------------------------------------
# 1. Define the required CSV columns
# --------------------------------------------------

REQUIRED_COLUMNS = [
    "part_number",
    "component",
    "equipment_type",
    "rated_pressure_bar",
    "max_flow_lpm",
    "material",
    "inspection_interval_days",
    "maintenance_sop",
    "notes",
]


# --------------------------------------------------
# 2. Load equipment specifications
# --------------------------------------------------

def load_equipment_specs(
    csv_path: str | Path = EQUIPMENT_CSV_PATH
) -> list[dict]:

    """
    Read the equipment CSV and convert each row
    into a document containing text and metadata.

    Args:
        csv_path: Location of the equipment CSV file.

    Returns:
        A list of dictionaries containing text and metadata.
    """

    # Check whether the CSV file exists
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Equipment CSV file not found: {csv_path}"
        )

    # Read the CSV file using Pandas
    df = pd.read_csv(csv_path)

    # Check whether all required columns are present
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required CSV columns: {missing_columns}"
        )

    # Replace empty cells with empty strings
    df = df.fillna("")

    # Store the converted documents
    documents = []

    # Process each CSV row
    for index, row in df.iterrows():

        # Convert the row into readable text
        text = "\n".join(
            f"{column.replace('_', ' ').title()}: {row[column]}"
            for column in REQUIRED_COLUMNS
        )

        # Create metadata for the document
        metadata = {
            "source": csv_path.name,
            "part_number": str(row["part_number"]),
            "component": str(row["component"]),
            "document_type": "equipment_specification",
            "row_number": int(index) + 1,
        }

        # Combine text and metadata
        document = {
            "text": text,
            "metadata": metadata,
        }

        documents.append(document)

    return documents