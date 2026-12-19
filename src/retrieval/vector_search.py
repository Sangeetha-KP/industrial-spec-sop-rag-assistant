"""
Vector Search using FAISS

This module:
1. Converts document chunks into embeddings.
2. Builds a FAISS similarity index.
3. Searches for relevant documents using a query.
4. Saves and loads the index and its documents.
"""

import json
from pathlib import Path

import faiss
import numpy as np

from src.config import VECTOR_STORE_DIR
from src.embeddings.embedding_model import EmbeddingModel


# --------------------------------------------------
# 1. Define the Vector Search class
# --------------------------------------------------

class VectorSearch:
    """
    Performs semantic search using FAISS.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
    ):
        """
        Initialize vector search.

        Args:
            embedding_model: Loaded embedding model.
        """

        self.embedding_model = embedding_model

        self.index = None

        self.documents = []

        self.embedding_dimension = (
            embedding_model.get_embedding_dimension()
        )

    # --------------------------------------------------
    # 2. Build the FAISS index
    # --------------------------------------------------

    def build_index(
        self,
        documents: list[dict],
    ) -> None:
        """
        Generate embeddings and store them in FAISS.

        Args:
            documents: List of text and metadata dictionaries.
        """

        if not documents:
            raise ValueError(
                "Cannot build an index with no documents."
            )

        # Extract text from every document
        texts = []

        for document in documents:

            if "text" not in document:
                raise ValueError(
                    "Every document must contain a text field."
                )

            if "metadata" not in document:
                raise ValueError(
                    "Every document must contain a metadata field."
                )

            if not document["text"].strip():
                raise ValueError(
                    "Document text cannot be empty."
                )

            texts.append(document["text"])

        print("Generating document embeddings...")

        # Convert documents into numerical vectors
        embeddings = self.embedding_model.embed_texts(texts)

        # Make sure vectors have the expected dimension
        if embeddings.shape[1] != self.embedding_dimension:
            raise ValueError(
                "Embedding dimension does not match FAISS index."
            )

        # FAISS requires a contiguous float32 array
        embeddings = np.ascontiguousarray(
            embeddings,
            dtype=np.float32,
        )

        # Create an inner-product similarity index
        # Since embeddings are normalized, inner product
        # is equivalent to cosine similarity.
        self.index = faiss.IndexFlatIP(
            self.embedding_dimension
        )

        # Add all document vectors
        self.index.add(embeddings)

        # Keep documents in the same order as FAISS vectors
        self.documents = documents

        print("FAISS index built successfully!")
        print(f"Indexed documents: {self.index.ntotal}")

    # --------------------------------------------------
    # 3. Search for relevant documents
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Find the most similar documents for a user query.

        Args:
            query: User's question.
            top_k: Maximum number of results.

        Returns:
            Ranked documents with similarity scores.
        """

        if self.index is None:
            raise ValueError(
                "FAISS index is not built or loaded."
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Convert the user query into an embedding
        query_vector = self.embedding_model.embed_query(query)

        # FAISS expects a two-dimensional array
        query_vector = np.ascontiguousarray(
            query_vector.reshape(1, -1),
            dtype=np.float32,
        )

        # Retrieve no more than the available documents
        result_count = min(top_k, self.index.ntotal)

        # Search the FAISS index
        scores, indices = self.index.search(
            query_vector,
            result_count,
        )

        results = []

        # Convert FAISS results into readable dictionaries
        for score, index_position in zip(
            scores[0],
            indices[0],
        ):

            if index_position < 0:
                continue

            document = self.documents[int(index_position)]

            results.append({
                "text": document["text"],
                "metadata": document["metadata"],
                "similarity_score": float(score),
            })

        return results

    # --------------------------------------------------
    # 4. Save the FAISS index and documents
    # --------------------------------------------------

    def save_index(
        self,
        directory: str | Path = VECTOR_STORE_DIR,
    ) -> None:
        """
        Save the FAISS index and matching documents.

        Args:
            directory: Destination folder.
        """

        if self.index is None:
            raise ValueError(
                "Build or load an index before saving."
            )

        directory = Path(directory)

        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        index_path = directory / "faiss_index.bin"

        documents_path = directory / "vector_documents.jsonl"

        # Save the FAISS index
        faiss.write_index(
            self.index,
            str(index_path),
        )

        # Save documents in the same order as the vectors
        with documents_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            for document in self.documents:

                file.write(
                    json.dumps(
                        document,
                        ensure_ascii=False,
                    ) + "\n"
                )

        print("FAISS index and documents saved successfully!")
        print(f"Index file: {index_path}")
        print(f"Documents file: {documents_path}")

    # --------------------------------------------------
    # 5. Load a previously saved index
    # --------------------------------------------------

    def load_index(
        self,
        directory: str | Path = VECTOR_STORE_DIR,
    ) -> None:
        """
        Load the saved FAISS index and documents.

        Args:
            directory: Folder containing saved files.
        """

        directory = Path(directory)

        index_path = directory / "faiss_index.bin"

        documents_path = directory / "vector_documents.jsonl"

        if not index_path.exists():
            raise FileNotFoundError(
                f"FAISS index not found: {index_path}"
            )

        if not documents_path.exists():
            raise FileNotFoundError(
                f"Document file not found: {documents_path}"
            )

        # Load the FAISS index
        loaded_index = faiss.read_index(
            str(index_path)
        )

        if loaded_index.d != self.embedding_dimension:
            raise ValueError(
                "Saved index dimension does not match "
                "the embedding model."
            )

        # Load the matching documents
        loaded_documents = []

        with documents_path.open(
            "r",
            encoding="utf-8",
        ) as file:

            for line in file:

                if line.strip():
                    loaded_documents.append(
                        json.loads(line)
                    )

        # Verify vector and document counts
        if loaded_index.ntotal != len(loaded_documents):
            raise ValueError(
                "FAISS index and document counts do not match."
            )

        self.index = loaded_index

        self.documents = loaded_documents

        print("FAISS index loaded successfully!")
        print(f"Loaded documents: {self.index.ntotal}")