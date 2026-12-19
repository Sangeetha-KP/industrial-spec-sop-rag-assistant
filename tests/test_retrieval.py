
"""
Unit tests for the Industrial Spec & SOP RAG Assistant.

These tests use mocked components.
No Groq or Gemini API calls are made.
No embedding model downloads are required.
"""

import pytest
from unittest.mock import Mock

from src.utils.citations import validate_citations


# --------------------------------------------------
# Test data
# --------------------------------------------------

SAMPLE_DOCUMENT = {
    "text": (
        "Part Number: VALVE-B12\n"
        "Component: Hydraulic Control Valve\n"
        "Rated Pressure Bar: 180\n"
        "Material: Stainless Steel"
    ),
    "metadata": {
        "source": "equipment_specs.csv",
        "part_number": "VALVE-B12",
        "row_number": 1,
        "document_type": "equipment_specification",
    },
}


# --------------------------------------------------
# TEST 1: Valid citation
# --------------------------------------------------

def test_valid_citation():

    answer = (
        "The rated pressure of VALVE-B12 is 180 bar. "
        "[Source: equipment_specs.csv, Row: 1]"
    )

    report = validate_citations(
        answer,
        [SAMPLE_DOCUMENT],
    )

    assert report["total_citations"] == 1
    assert report["all_valid"] is True
    assert len(report["valid_citations"]) == 1
    assert len(report["invalid_citations"]) == 0


# --------------------------------------------------
# TEST 2: Invalid / fabricated citation
# --------------------------------------------------

def test_invalid_citation():

    answer = (
        "The rated pressure is 180 bar. "
        "[Source: fake_manual.pdf, Page: 99]"
    )

    report = validate_citations(
        answer,
        [SAMPLE_DOCUMENT],
    )

    assert report["total_citations"] == 1
    assert report["all_valid"] is False
    assert len(report["invalid_citations"]) == 1


# --------------------------------------------------
# TEST 3: Empty evidence
# --------------------------------------------------


def test_empty_evidence():

    answer = (
        "I cannot determine this from the available documents."
    )

    report = validate_citations(
        answer,
        [],
    )

    # No citations should be detected.
    assert report["total_citations"] == 0

    # No invalid citations should exist.
    assert len(report["invalid_citations"]) == 0

    # Empty citations are not treated as validated citations.
    assert report["all_valid"] is False



# --------------------------------------------------
# TEST 4: RAG pipeline with mocked components
# --------------------------------------------------

def test_rag_pipeline_with_mocked_llm(monkeypatch):

    import src.generation.rag_pipeline as rag_module

    # Fake document loader.
    monkeypatch.setattr(
        rag_module,
        "combine_documents",
        lambda: [SAMPLE_DOCUMENT],
    )

    # Fake chunking.
    monkeypatch.setattr(
        rag_module,
        "chunk_documents",
        lambda documents: documents,
    )

    # Fake embedding model.
    fake_embedding_model = Mock()

    monkeypatch.setattr(
        rag_module,
        "EmbeddingModel",
        lambda: fake_embedding_model,
    )

    # Fake retriever.
    fake_retriever = Mock()

    fake_retriever.search.return_value = [
        SAMPLE_DOCUMENT
    ]

    fake_retriever.build_index.return_value = None

    monkeypatch.setattr(
        rag_module,
        "HybridSearch",
        lambda embedding_model: fake_retriever,
    )

    # Fake LLM response.
    # This replaces the real Groq client.
    fake_llm = Mock()

    fake_llm.generate_answer.return_value = (
        "The rated pressure of VALVE-B12 is 180 bar. "
        "[Source: equipment_specs.csv, Row: 1]"
    )

    monkeypatch.setattr(
        rag_module,
        "LLMClient",
        lambda: fake_llm,
    )

    # Initialize pipeline using mocked components.
    pipeline = rag_module.RAGPipeline(top_k=5)

    # Ask a question.
    result = pipeline.ask(
        "What is the rated pressure of VALVE-B12?"
    )

    # Verify answer.
    assert result["answer"]
    assert "180 bar" in result["answer"]

    # Verify retrieval.
    assert len(result["retrieved_documents"]) == 1

    # Verify citation validation.
    assert result["citation_report"]["total_citations"] == 1
    assert result["citation_report"]["all_valid"] is True
    assert result["citation_status"] == "passed"

    # Verify mocked LLM was called exactly once.
    fake_llm.generate_answer.assert_called_once()

    # Verify retriever was used.
    fake_retriever.search.assert_called_once()


# --------------------------------------------------
# TEST 5: RAG pipeline with no retrieved evidence
# --------------------------------------------------

def test_rag_pipeline_without_evidence(monkeypatch):

    import src.generation.rag_pipeline as rag_module

    monkeypatch.setattr(
        rag_module,
        "combine_documents",
        lambda: [SAMPLE_DOCUMENT],
    )

    monkeypatch.setattr(
        rag_module,
        "chunk_documents",
        lambda documents: documents,
    )

    fake_embedding_model = Mock()

    monkeypatch.setattr(
        rag_module,
        "EmbeddingModel",
        lambda: fake_embedding_model,
    )

    fake_retriever = Mock()

    fake_retriever.search.return_value = []

    fake_retriever.build_index.return_value = None

    monkeypatch.setattr(
        rag_module,
        "HybridSearch",
        lambda embedding_model: fake_retriever,
    )

    fake_llm = Mock()

    fake_llm.generate_answer.return_value = (
        "I cannot determine this from the available documents."
    )

    monkeypatch.setattr(
        rag_module,
        "LLMClient",
        lambda: fake_llm,
    )

    pipeline = rag_module.RAGPipeline(top_k=5)

    result = pipeline.ask(
        "What is the warranty expiry date of VALVE-B12?"
    )

    assert result["answer"]

    assert len(result["retrieved_documents"]) == 0

    assert result["citation_report"]["total_citations"] == 0

    assert len(
    result["citation_report"]["invalid_citations"]
    ) == 0

    fake_llm.generate_answer.assert_called_once()

    fake_retriever.search.assert_called_once()
