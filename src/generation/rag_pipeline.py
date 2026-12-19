
"""
RAG Pipeline

Connects:
1. Document ingestion
2. Text chunking
3. Hybrid retrieval
4. LLM answer generation
5. Citation validation

Provides one simple interface for asking questions
about the industrial safety knowledge base.
"""

from src.ingestion.document_processor import combine_documents
from src.chunking.text_splitter import chunk_documents
from src.embeddings.embedding_model import EmbeddingModel
from src.retrieval.hybrid_search import HybridSearch
from src.generation.llm_client import LLMClient
from src.utils.citations import validate_citations


# --------------------------------------------------
# 1. Define the RAG Pipeline
# --------------------------------------------------

class RAGPipeline:
    """
    Coordinates retrieval, answer generation,
    and citation validation.
    """

    def __init__(self, top_k: int = 5):
        """
        Initialize the complete RAG system.

        Args:
            top_k: Number of documents to retrieve
                   for each user question.
        """

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero."
            )

        self.top_k = top_k

        print("\nInitializing RAG Pipeline...")

        # Step 1: Load PDF and CSV documents
        print("\nStep 1: Loading documents...")

        documents = combine_documents()

        if not documents:
            raise ValueError(
                "No documents were loaded from the knowledge base."
            )

        print(f"Documents loaded: {len(documents)}")

        # Step 2: Split documents into chunks
        print("\nStep 2: Creating document chunks...")

        self.chunks = chunk_documents(documents)

        if not self.chunks:
            raise ValueError(
                "Document chunking produced no chunks."
            )

        print(f"Document chunks created: {len(self.chunks)}")

        # Step 3: Initialize the embedding model
        print("\nStep 3: Loading embedding model...")

        embedding_model = EmbeddingModel()

        # Step 4: Build the hybrid retrieval system
        print("\nStep 4: Building hybrid retrieval...")

        self.retriever = HybridSearch(embedding_model)

        self.retriever.build_index(self.chunks)

        # Step 5: Initialize the LLM client
        print("\nStep 5: Initializing LLM client...")

        self.llm = LLMClient()

        print("\nRAG Pipeline initialized successfully!")

    # --------------------------------------------------
    # 2. Ask a question
    # --------------------------------------------------

    def ask(self, query: str) -> dict:
        """
        Retrieve evidence, generate an answer,
        and validate its citations.

        Args:
            query: User's question.

        Returns:
            Dictionary containing the answer,
            retrieved evidence, and citation report.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError(
                "Question cannot be empty."
            )

        print("\n======================================")
        print("USER QUESTION")
        print("======================================")
        print(query)

        # Step 1: Retrieve relevant evidence
        print("\nStep 1: Retrieving relevant evidence...")

        retrieved_documents = self.retriever.search(
            query.strip(),
            top_k=self.top_k,
        )

        print(
            f"Retrieved documents: {len(retrieved_documents)}"
        )

        # Step 2: Generate the grounded answer
        print("\nStep 2: Generating grounded answer...")

        answer = self.llm.generate_answer(
            query.strip(),
            retrieved_documents,
        )

        # Step 3: Validate generated citations
        print("\nStep 3: Validating citations...")

        citation_report = validate_citations(
            answer,
            retrieved_documents,
        )

        # Step 4: Return the complete result
        result = {
            "question": query.strip(),
            "answer": answer,
            "retrieved_documents": retrieved_documents,
            "citation_report": citation_report,
            "citation_status": citation_report["status"],
        }

        print("\nRAG question processing completed!")

        return result

    # --------------------------------------------------
    # 3. Display a readable answer
    # --------------------------------------------------

    @staticmethod
    def display_result(result: dict) -> None:
        """
        Print the answer and citation validation report.
        """

        print("\n")
        print("=" * 55)
        print("INDUSTRIAL SPEC & SOP RAG ASSISTANT")
        print("=" * 55)

        print("\nQUESTION:")
        print(result["question"])

        print("\nANSWER:")
        print(result["answer"])

        print("\nCITATION VALIDATION:")
        report = result["citation_report"]

        print("Total citations:", report["total_citations"])

        print(
            "Valid citations:",
            len(report["valid_citations"]),
        )

        print(
            "Invalid citations:",
            len(report["invalid_citations"]),
        )

        print(
            "Validation status:",
            report["status"].upper(),
        )

        print("\n" + "=" * 55)
