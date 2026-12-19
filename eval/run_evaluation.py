
"""
Evaluation Runner - Phase 8 Step 2

Evaluates the Industrial Spec & SOP RAG Assistant.

Metrics:
1. Answer / abstention behaviour accuracy
2. Citation validity on answerable questions only
3. Expected-source coverage on answerable questions only
4. Semantic similarity using local SentenceTransformer embeddings

No additional LLM API calls are needed for semantic scoring.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from src.generation.rag_pipeline import RAGPipeline
from src.embeddings.embedding_model import EmbeddingModel


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

GOLDEN_EVAL_PATH = PROJECT_ROOT / "eval" / "golden_eval.json"

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "eval"
    / "results"
    / "evaluation_results.csv"
)


# --------------------------------------------------
# 2. Abstention detection
# --------------------------------------------------

ABSTENTION_PHRASES = [
    "cannot determine this from the available documents",
    "cannot determine from the available documents",
    "not enough information",
    "insufficient evidence",
    "no relevant evidence was retrieved",
    "documents do not provide",
    "i cannot answer",
    "i cannot determine",
    "i don't have enough information",
    "not available in the provided documents",
]


def is_abstention(answer: str) -> bool:
    """Check whether the assistant declined to answer."""

    normalized = answer.lower()

    return any(
        phrase in normalized
        for phrase in ABSTENTION_PHRASES
    )


# --------------------------------------------------
# 3. Load the golden evaluation dataset
# --------------------------------------------------

def load_golden_dataset() -> list:
    """Load and validate golden_eval.json."""

    if not GOLDEN_EVAL_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {GOLDEN_EVAL_PATH}"
        )

    with open(
        GOLDEN_EVAL_PATH,
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError("Dataset must be a JSON object.")

    questions = data.get("questions")

    if not isinstance(questions, list) or not questions:
        raise ValueError(
            "Dataset must contain a non-empty questions list."
        )

    required_fields = {
        "id",
        "category",
        "question",
        "reference_answer",
        "source",
        "expected_behavior",
    }

    seen_ids = set()

    for index, item in enumerate(questions, start=1):

        if not isinstance(item, dict):
            raise ValueError(
                f"Question {index} must be a JSON object."
            )

        missing = required_fields - set(item.keys())

        if missing:
            raise ValueError(
                f"Question {index} missing fields: {sorted(missing)}"
            )

        if item["id"] in seen_ids:
            raise ValueError(
                f"Duplicate question ID: {item['id']}"
            )

        seen_ids.add(item["id"])

        if item["expected_behavior"] not in {"answer", "abstain"}:
            raise ValueError(
                f"Invalid expected behavior in {item['id']}"
            )

    return questions


# --------------------------------------------------
# 4. Check expected source in valid citations
# --------------------------------------------------

def check_expected_source(
    expected_source,
    citation_report: dict,
) -> bool:
    """
    Return True when the expected source appears
    in the list of valid citations.
    """

    if not expected_source:
        return False

    expected_name = Path(expected_source).name.lower()

    valid_citations = citation_report.get(
        "valid_citations", []
    )

    for citation in valid_citations:

        actual_source = citation.get("source", "")

        actual_name = Path(actual_source).name.lower()

        if actual_name == expected_name:
            return True

    return False


# --------------------------------------------------
# 5. Evaluate one question
# --------------------------------------------------

def evaluate_question(
    pipeline: RAGPipeline,
    item: dict,
) -> dict:
    """Run one question through the RAG pipeline."""

    question_id = item["id"]

    print("\n" + "=" * 60)
    print(f"Evaluating {question_id}")
    print("=" * 60)

    print("Category:", item["category"])
    print("Question:", item["question"])

    try:

        result = pipeline.ask(item["question"])

        answer = result.get("answer", "")

        citation_report = result.get(
            "citation_report", {}
        )

        if not isinstance(citation_report, dict):
            citation_report = {}

        actual_abstention = is_abstention(answer)

        expected_behavior = item["expected_behavior"]

        if expected_behavior == "abstain":
            behavior_correct = actual_abstention
        else:
            behavior_correct = (
                bool(answer.strip()) and not actual_abstention
            )

        # Only answerable questions require citations.
        answerable = expected_behavior == "answer"

        total_citations = citation_report.get(
            "total_citations", 0
        )

        valid_citations = citation_report.get(
            "valid_citations", []
        )

        invalid_citations = citation_report.get(
            "invalid_citations", []
        )

        all_valid = citation_report.get(
            "all_valid", False
        )

        if not isinstance(valid_citations, list):
            valid_citations = []

        if not isinstance(invalid_citations, list):
            invalid_citations = []

        citation_valid = (
            answerable
            and total_citations > 0
            and all_valid
            and len(invalid_citations) == 0
        )

        expected_source = item.get("source")

        source_cited = (
            check_expected_source(
                expected_source,
                citation_report,
            )
            if answerable
            else False
        )

        print("Expected behaviour:", expected_behavior)

        print(
            "Actual behaviour:",
            "abstain" if actual_abstention else "answer",
        )

        print("Behaviour correct:", behavior_correct)

        print("Answerable question:", answerable)

        if answerable:
            print("Citation valid:", citation_valid)
            print("Expected source cited:", source_cited)

        return {
            "id": question_id,
            "category": item["category"],
            "question": item["question"],
            "expected_behavior": expected_behavior,
            "actual_behavior": (
                "abstain" if actual_abstention else "answer"
            ),
            "behavior_correct": behavior_correct,
            "reference_answer": item["reference_answer"],
            "generated_answer": answer,
            "expected_source": expected_source or "",
            "answerable": answerable,
            "citation_valid": citation_valid,
            "expected_source_cited": source_cited,
            "total_citations": total_citations,
            "valid_citations": len(valid_citations),
            "invalid_citations": len(invalid_citations),
            "semantic_similarity": 0.0,
            "semantic_pass": False,
            "error": "",
        }

    except Exception as error:

        print(f"ERROR in {question_id}: {error}")

        return {
            "id": question_id,
            "category": item["category"],
            "question": item["question"],
            "expected_behavior": item["expected_behavior"],
            "actual_behavior": "error",
            "behavior_correct": False,
            "reference_answer": item["reference_answer"],
            "generated_answer": "",
            "expected_source": item.get("source") or "",
            "answerable": item["expected_behavior"] == "answer",
            "citation_valid": False,
            "expected_source_cited": False,
            "total_citations": 0,
            "valid_citations": 0,
            "invalid_citations": 0,
            "semantic_similarity": 0.0,
            "semantic_pass": False,
            "error": str(error),
        }


# --------------------------------------------------
# 6. Calculate semantic similarity locally
# --------------------------------------------------

def calculate_semantic_similarity(
    results: list,
    embedding_model: EmbeddingModel,
    threshold: float,
) -> None:
    """
    Compare reference answers and generated answers
    using SentenceTransformer embeddings.

    This function does not call the Groq API.

    Similarity is calculated using cosine similarity.
    """

    answerable_results = [
        row for row in results
        if row["answerable"] and not row["error"]
    ]

    if not answerable_results:
        print("\nNo successful answerable questions to score.")
        return

    texts = []

    for row in answerable_results:

        texts.append(row["reference_answer"])

        texts.append(row["generated_answer"])

    print("\nGenerating local semantic embeddings...")

    vectors = embedding_model.embed_texts(texts)

    vectors = np.asarray(vectors, dtype=np.float32)

    if vectors.ndim != 2:
        raise ValueError(
            "Embedding model returned an invalid matrix."
        )

    if vectors.shape[0] != len(texts):
        raise ValueError(
            "Embedding count does not match input text count."
        )

    # Each consecutive pair represents:
    # reference answer, generated answer.
    vectors = vectors.reshape(
        len(answerable_results),
        2,
        vectors.shape[1],
    )

    references = vectors[:, 0, :]
    generated = vectors[:, 1, :]

    # Cosine similarity = dot product / product of magnitudes.
    dot_products = np.sum(
        references * generated,
        axis=1,
    )

    reference_norms = np.linalg.norm(
        references,
        axis=1,
    )

    generated_norms = np.linalg.norm(
        generated,
        axis=1,
    )

    denominators = reference_norms * generated_norms

    similarities = np.divide(
        dot_products,
        denominators,
        out=np.zeros_like(dot_products),
        where=denominators != 0,
    )

    similarities = np.clip(
        similarities,
        -1.0,
        1.0,
    )

    for row, similarity in zip(
        answerable_results,
        similarities,
    ):

        row["semantic_similarity"] = round(
            float(similarity),
            4,
        )

        row["semantic_pass"] = (
            similarity >= threshold
        )

        print(
            f"{row['id']}: "
            f"Semantic similarity = {similarity:.4f}"
        )


# --------------------------------------------------
# 7. Save detailed results to CSV
# --------------------------------------------------

def save_results(
    results: list,
    output_path: Path,
) -> None:
    """Save evaluation results to CSV."""

    if not results:
        raise ValueError("No results to save.")

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fieldnames = list(results[0].keys())

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        writer.writerows(results)

    print("\nDetailed results saved to:")
    print(output_path)


# --------------------------------------------------
# 8. Print final evaluation summary
# --------------------------------------------------

def print_summary(
    results: list,
    similarity_threshold: float,
) -> None:
    """Print README-friendly evaluation metrics."""

    total = len(results)

    successful_runs = sum(
        1 for row in results
        if not row["error"]
    )

    behavior_correct = sum(
        1 for row in results
        if row["behavior_correct"]
    )

    # Separate answerable and out-of-scope questions.
    answerable_results = [
        row for row in results
        if row["expected_behavior"] == "answer"
    ]

    abstention_results = [
        row for row in results
        if row["expected_behavior"] == "abstain"
    ]

    answerable_total = len(answerable_results)

    abstention_total = len(abstention_results)

    # Citation metrics use ONLY answerable questions.
    valid_citation_count = sum(
        1 for row in answerable_results
        if row["citation_valid"]
    )

    source_coverage_count = sum(
        1 for row in answerable_results
        if row["expected_source_cited"]
    )

    # Semantic metrics use successful answerable questions.
    semantic_results = [
        row for row in answerable_results
        if not row["error"]
    ]

    semantic_scores = [
        row["semantic_similarity"]
        for row in semantic_results
    ]

    average_similarity = (
        float(np.mean(semantic_scores))
        if semantic_scores
        else 0.0
    )

    semantic_pass_count = sum(
        1 for row in semantic_results
        if row["semantic_pass"]
    )

    behavior_accuracy = (
        behavior_correct / total * 100
        if total else 0.0
    )

    citation_rate = (
        valid_citation_count / answerable_total * 100
        if answerable_total else 0.0
    )

    source_coverage = (
        source_coverage_count / answerable_total * 100
        if answerable_total else 0.0
    )

    semantic_pass_rate = (
        semantic_pass_count / len(semantic_results) * 100
        if semantic_results else 0.0
    )

    print("\n")
    print("=" * 76)
    print("INDUSTRIAL SPEC & SOP RAG ASSISTANT")
    print("FINAL EVALUATION REPORT")
    print("=" * 76)

    print(
        f"{'METRIC':<43}"
        f"{'SCORE':>15}"
        f"{'DETAIL':>18}"
    )

    print("-" * 76)

    print(
        f"{'Total evaluation questions':<43}"
        f"{total:>15}"
        f"{'':>18}"
    )

    print(
        f"{'Successful pipeline runs':<43}"
        f"{successful_runs:>15}"
        f"{'':>18}"
    )

    print(
        f"{'Answer/abstention behaviour accuracy':<43}"
        f"{behavior_accuracy:>14.2f}%"
        f"{behavior_correct}/{total:>10}"
    )

    print("-" * 76)

    print("ANSWERABLE QUESTION METRICS")

    print(
        f"{'Answerable questions':<43}"
        f"{answerable_total:>15}"
    )

    print(
        f"{'Citation validity':<43}"
        f"{citation_rate:>14.2f}%"
        f"{valid_citation_count}/{answerable_total:>10}"
    )

    print(
        f"{'Expected-source coverage':<43}"
        f"{source_coverage:>14.2f}%"
        f"{source_coverage_count}/{answerable_total:>10}"
    )

    print(
        f"{'Average semantic similarity':<43}"
        f"{average_similarity:>15.4f}"
    )

    print(
        f"{'Semantic scores above threshold':<43}"
        f"{semantic_pass_rate:>14.2f}%"
        f"{semantic_pass_count}/{len(semantic_results):>10}"
    )

    print("-" * 76)

    print("OUT-OF-SCOPE METRICS")

    correct_abstentions = sum(
        1 for row in abstention_results
        if row["behavior_correct"]
    )

    abstention_accuracy = (
        correct_abstentions / abstention_total * 100
        if abstention_total else 0.0
    )

    print(
        f"{'Correct abstentions':<43}"
        f"{abstention_accuracy:>14.2f}%"
        f"{correct_abstentions}/{abstention_total:>10}"
    )

    print("-" * 76)

    print("CATEGORY-WISE BEHAVIOUR")

    for category in sorted(
        set(row["category"] for row in results)
    ):

        category_rows = [
            row for row in results
            if row["category"] == category
        ]

        correct = sum(
            1 for row in category_rows
            if row["behavior_correct"]
        )

        print(
            f"{category:<43}"
            f"{correct}/{len(category_rows):>15}"
        )

    print("=" * 76)

    print(
        "Semantic threshold:",
        similarity_threshold,
    )

    print(
        "Note: Semantic similarity measures textual meaning "
        "similarity, not factual correctness."
    )

    print(
        "Citation metrics exclude expected abstention questions."
    )

    print("=" * 76)


# --------------------------------------------------
# 9. Main function
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the Industrial RAG Assistant."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Number of questions to evaluate.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output CSV path.",
    )

    parser.add_argument(
        "--similarity-threshold",
        type=float,
        default=0.70,
        help="Semantic similarity threshold.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero.")

    if not -1.0 <= args.similarity_threshold <= 1.0:
        parser.error(
            "Similarity threshold must be between -1 and 1."
        )

    # Load dataset.
    print("\nLoading golden evaluation dataset...")

    questions = load_golden_dataset()

    print("Total questions:", len(questions))

    print(
        "Category distribution:",
        dict(Counter(q["category"] for q in questions)),
    )

    if args.limit is not None:
        questions = questions[:args.limit]

    print(
        "\nQuestions selected:",
        len(questions),
    )

    # Initialize RAG pipeline once.
    print("\nInitializing RAG pipeline...")

    pipeline = RAGPipeline(top_k=5)

    # Run all selected questions.
    results = []

    for item in questions:

        result = evaluate_question(
            pipeline,
            item,
        )

        results.append(result)

    # Initialize local embedding model for semantic scoring.
    print("\nInitializing local semantic evaluation model...")

    embedding_model = EmbeddingModel()

    calculate_semantic_similarity(
        results,
        embedding_model,
        args.similarity_threshold,
    )

    # Save results.
    output_path = Path(args.output)

    save_results(
        results,
        output_path,
    )

    # Print final summary.
    print_summary(
        results,
        args.similarity_threshold,
    )


# --------------------------------------------------
# 10. Entry point
# --------------------------------------------------

if __name__ == "__main__":
    main()
