"""
Hybrid Search

Combines:
1. FAISS vector search for semantic similarity.
2. BM25 keyword search for exact keyword matching.

Uses Reciprocal Rank Fusion (RRF) to combine
the rankings from both retrieval systems.
"""

from src.embeddings.embedding_model import EmbeddingModel

from src.retrieval.vector_search import VectorSearch
from src.retrieval.keyword_search import KeywordSearch


# --------------------------------------------------
# 1. Hybrid Search configuration
# --------------------------------------------------

DEFAULT_TOP_K = 5

RRF_CONSTANT = 60


# --------------------------------------------------
# 2. Define the Hybrid Search class
# --------------------------------------------------

class HybridSearch:
    """
    Combines FAISS and BM25 retrieval using RRF.
    """

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        rrf_constant: int = RRF_CONSTANT,
    ):
        """
        Initialize both retrieval systems.

        Args:
            embedding_model: Loaded embedding model.
            rrf_constant: Constant used in RRF scoring.
        """

        if rrf_constant <= 0:
            raise ValueError(
                "RRF constant must be greater than zero."
            )

        self.rrf_constant = rrf_constant

        # Initialize FAISS vector search
        self.vector_search = VectorSearch(
            embedding_model
        )

        # Initialize BM25 keyword search
        self.keyword_search = KeywordSearch()

        self.documents = []

    # --------------------------------------------------
    # 3. Build both retrieval indexes
    # --------------------------------------------------

    def build_index(
        self,
        documents: list[dict],
    ) -> None:
        """
        Build FAISS and BM25 indexes using the same documents.

        Args:
            documents: List of chunked documents.
        """

        if not documents:
            raise ValueError(
                "Cannot build hybrid search with no documents."
            )

        # Build the FAISS index
        self.vector_search.build_index(documents)

        # Build the BM25 index
        self.keyword_search.build_index(documents)

        # Keep the original documents
        self.documents = documents

        print("\nHybrid retrieval indexes built successfully!")

        print(
            f"Total indexed documents: {len(self.documents)}"
        )

    # --------------------------------------------------
    # 4. Apply Reciprocal Rank Fusion
    # --------------------------------------------------

    def reciprocal_rank_fusion(
        self,
        vector_results: list[dict],
        keyword_results: list[dict],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """
        Combine FAISS and BM25 rankings using RRF.

        Args:
            vector_results: Results returned by FAISS.
            keyword_results: Results returned by BM25.
            top_k: Number of final results.

        Returns:
            Unified ranked results.
        """

        # Store merged results using unique chunk IDs
        fused_results = {}

        # Process both retrieval result lists
        retrieval_lists = [
            ("vector", vector_results),
            ("keyword", keyword_results),
        ]

        for search_type, results in retrieval_lists:

            # Ranking starts from position 1
            for rank, result in enumerate(results, start=1):

                metadata = result["metadata"]

                # Each chunk should have a unique identifier
                chunk_id = metadata.get("chunk_id")

                if not chunk_id:
                    raise ValueError(
                        "Retrieved document is missing chunk_id."
                    )

                # Create an entry if this is a new document
                if chunk_id not in fused_results:

                    fused_results[chunk_id] = {
                        "text": result["text"],
                        "metadata": metadata,
                        "vector_score": None,
                        "bm25_score": None,
                        "vector_rank": None,
                        "bm25_rank": None,
                        "rrf_score": 0.0,
                    }

                entry = fused_results[chunk_id]

                # Add the RRF contribution
                entry["rrf_score"] += (
                    1.0 / (self.rrf_constant + rank)
                )

                # Preserve the original search score and rank
                if search_type == "vector":

                    entry["vector_score"] = (
                        result["similarity_score"]
                    )

                    entry["vector_rank"] = rank

                else:

                    entry["bm25_score"] = (
                        result["bm25_score"]
                    )

                    entry["bm25_rank"] = rank

        # Sort documents by highest RRF score
        ranked_results = sorted(
            fused_results.values(),
            key=lambda result: result["rrf_score"],
            reverse=True,
        )

        return ranked_results[:top_k]

    # --------------------------------------------------
    # 5. Perform hybrid search
    # --------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict]:
        """
        Search using FAISS and BM25, then combine results.

        Args:
            query: User's search question.
            top_k: Number of final results.

        Returns:
            Ranked hybrid search results.
        """

        if not self.documents:
            raise ValueError(
                "Build the hybrid indexes before searching."
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Search query cannot be empty."
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        # Retrieve a larger candidate list from both systems
        candidate_k = min(
            top_k * 3,
            len(self.documents),
        )

        # Search using FAISS
        vector_results = self.vector_search.search(
            query,
            top_k=candidate_k,
        )

        # Search using BM25
        keyword_results = self.keyword_search.search(
            query,
            top_k=candidate_k,
        )

        # Combine both result lists using RRF
        hybrid_results = self.reciprocal_rank_fusion(
            vector_results,
            keyword_results,
            top_k=top_k,
        )

        return hybrid_results