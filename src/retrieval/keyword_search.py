"""
Keyword Search using BM25.

This module:
1. Tokenizes document text.
2. Builds a BM25 keyword search index.
3. Searches documents using matching keywords.
4. Returns ranked results with source metadata.
"""

import re

from rank_bm25 import BM25Okapi


# --------------------------------------------------
# 1. Define the Keyword Search class
# --------------------------------------------------

class KeywordSearch:
    """
    Performs keyword-based document retrieval using BM25.
    """

    def __init__(self):
        """
        Initialize the keyword search system.
        """

        self.bm25 = None

        self.documents = []

        self.tokenized_corpus = []

    # --------------------------------------------------
    # 2. Convert text into searchable tokens
    # --------------------------------------------------

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """
        Convert text into lowercase searchable tokens.

        Equipment identifiers such as VALVE-B12 are
        preserved as individual tokens.

        Args:
            text: Original text.

        Returns:
            A list of lowercase tokens.
        """

        if not isinstance(text, str):
            raise ValueError("Input text must be a string.")

        # Find words, numbers and hyphenated identifiers
        tokens = re.findall(
            r"[a-z0-9]+(?:-[a-z0-9]+)*",
            text.lower(),
        )

        return tokens

    # --------------------------------------------------
    # 3. Build the BM25 index
    # --------------------------------------------------

    def build_index(
        self,
        documents: list[dict],
    ) -> None:
        """
        Build a BM25 index from document chunks.

        Args:
            documents: List of text and metadata dictionaries.
        """

        if not documents:
            raise ValueError(
                "Cannot build BM25 index with no documents."
            )

        tokenized_corpus = []

        for index, document in enumerate(documents):

            # Validate document structure
            if "text" not in document:
                raise ValueError(
                    f"Document {index} has no text field."
                )

            if "metadata" not in document:
                raise ValueError(
                    f"Document {index} has no metadata field."
                )

            # Tokenize document text
            tokens = self.tokenize(document["text"])

            if not tokens:
                raise ValueError(
                    f"Document {index} contains no searchable text."
                )

            tokenized_corpus.append(tokens)

        # Create the BM25 ranking model
        self.bm25 = BM25Okapi(tokenized_corpus)

        # Keep original documents in matching order
        self.documents = documents

        self.tokenized_corpus = tokenized_corpus

        print("BM25 index built successfully!")
        print(f"Indexed documents: {len(self.documents)}")

    # --------------------------------------------------
    # 4. Search documents using keywords
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> list[dict]:
        """
        Search for documents using BM25 relevance scores.

        Args:
            query: User's search question.
            top_k: Maximum number of results.

        Returns:
            Ranked documents with BM25 scores.
        """

        if self.bm25 is None:
            raise ValueError(
                "BM25 index is not built."
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Convert the query into tokens
        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        # Calculate BM25 relevance scores
        scores = self.bm25.get_scores(query_tokens)

        # Rank document positions by descending score
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []

        # Select the highest-ranked documents
        for index in ranked_indices[:top_k]:

            score = float(scores[index])

            # Skip documents with no keyword match
            if score <= 0:
                continue

            document = self.documents[index]

            results.append({
                "text": document["text"],
                "metadata": document["metadata"],
                "bm25_score": score,
            })

        return results

    # --------------------------------------------------
    # 5. Return the number of indexed documents
    # --------------------------------------------------

    def get_document_count(self) -> int:
        """
        Return the number of documents in the BM25 index.
        """

        return len(self.documents)