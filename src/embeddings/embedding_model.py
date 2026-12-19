"""
Embedding Model

Converts text documents into numerical vectors
using a pretrained Sentence Transformer model.

These vectors will later be used for semantic search.
"""

from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Model configuration
# --------------------------------------------------

DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_DEVICE = "cpu"

EMBEDDING_DIMENSION = 384


# --------------------------------------------------
# 2. Define the embedding model class
# --------------------------------------------------

class EmbeddingModel:
    """
    Loads a sentence-transformer model and generates
    numerical embeddings for text.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        device: str = DEFAULT_DEVICE,
    ):
        """
        Initialize the embedding model.

        Args:
            model_name: Name of the pretrained model.
            device: Device used for model execution.
        """

        self.model_name = model_name
        self.device = device

        print(f"Loading embedding model: {model_name}")

        # Load the pretrained model
        self.model = SentenceTransformer(
            model_name,
            device=device,
        )

        # Get the actual embedding dimension
        self.embedding_dimension = (
            self.model.get_sentence_embedding_dimension()
        )

        if self.embedding_dimension != EMBEDDING_DIMENSION:
            raise ValueError(
                "Unexpected embedding dimension: "
                f"{self.embedding_dimension}"
            )

        print("Embedding model loaded successfully!")
        print(
            f"Embedding dimension: {self.embedding_dimension}"
        )

    # --------------------------------------------------
    # 3. Convert multiple texts into embeddings
    # --------------------------------------------------

    def embed_texts(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        """
        Convert multiple text strings into embeddings.

        Args:
            texts: A list or sequence of text strings.

        Returns:
            A NumPy array with shape:
            (number of texts, embedding dimension).
        """

        if not texts:
            raise ValueError(
                "The text collection cannot be empty."
            )

        if not all(
            isinstance(text, str) and text.strip()
            for text in texts
        ):
            raise ValueError(
                "Every input must be a non-empty string."
            )

        # Generate numerical embeddings
        embeddings = self.model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(
            embeddings,
            dtype=np.float32,
        )

    # --------------------------------------------------
    # 4. Convert a single query into an embedding
    # --------------------------------------------------

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        """
        Convert one user query into an embedding.

        Args:
            query: User's search question.

        Returns:
            A one-dimensional NumPy vector.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Query must be a non-empty string."
            )

        # Generate the query embedding
        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return np.asarray(
            embedding,
            dtype=np.float32,
        )

    # --------------------------------------------------
    # 5. Return the embedding dimension
    # --------------------------------------------------

    def get_embedding_dimension(self) -> int:
        """
        Return the number of values in each embedding.
        """

        return self.embedding_dimension