"""
Project configuration.

This file stores important project paths and environment variables.
Other Python files can import these settings instead of writing
the same paths repeatedly.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# --------------------------------------------------
# 1. Find the project root directory
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------
# 2. Load environment variables from the .env file
# --------------------------------------------------

ENV_FILE = PROJECT_ROOT / ".env"

load_dotenv(ENV_FILE)


# --------------------------------------------------
# 3. Define data directories
# --------------------------------------------------

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

MANUALS_DIR = RAW_DATA_DIR / "manuals"

SPECIFICATIONS_DIR = RAW_DATA_DIR / "specifications"

PROCESSED_DIR = DATA_DIR / "processed"

EVALUATION_DIR = DATA_DIR / "evaluation"


# --------------------------------------------------
# 4. Define important file paths
# --------------------------------------------------

EQUIPMENT_CSV_PATH = (
    SPECIFICATIONS_DIR / "equipment_specs.csv"
)

GOLDEN_EVAL_PATH = (
    PROJECT_ROOT / "eval" / "golden_eval.json"
)


# --------------------------------------------------
# 5. Define vector store directory
# --------------------------------------------------

VECTOR_STORE_DIR = PROJECT_ROOT / "vector_store"


# --------------------------------------------------
# 6. Read optional API keys
# --------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")