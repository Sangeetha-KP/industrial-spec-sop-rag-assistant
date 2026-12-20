# Industrial Spec & SOP RAG Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that answers questions about industrial equipment specifications, maintenance information, and construction safety procedures using document-grounded evidence.

The application combines **FAISS vector search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), Sentence Transformers, and a Groq-hosted LLM** to generate answers with source citations.

Users can interact with the assistant through an interactive Streamlit web interface.

---

## Project Overview

Industrial technical information is often distributed across PDF manuals, equipment specification sheets, and safety documents. Finding relevant information manually can be time-consuming.

This project addresses that problem by building a document-based question-answering assistant that:

- Processes PDF manuals and CSV specification sheets.
- Extracts document text and preserves source metadata.
- Splits documents into searchable chunks.
- Generates vector embeddings using Sentence Transformers.
- Retrieves relevant information using FAISS and BM25.
- Combines retrieval rankings using Reciprocal Rank Fusion.
- Generates answers using retrieved evidence and a Groq-hosted LLM.
- Validates generated citations against retrieved source metadata.
- Supports abstention when sufficient evidence is unavailable.
- Evaluates system behaviour using a 30-question golden dataset.

**Project purpose:** Educational, research, and AI/ML portfolio demonstration.

> **Safety disclaimer:** The equipment specification CSV contains synthetic training examples. This application is not a certified industrial safety system and must not be used as the sole authority for real industrial operations.

---

## System Architecture

The application follows a Retrieval-Augmented Generation architecture with separate document-processing and question-answering workflows.

### Architecture Diagram

```mermaid
flowchart TD
    A["PDF Manuals"] --> C["Document Ingestion"]
    B["CSV Specifications"] --> C

    C --> D["Text Extraction and Preprocessing"]
    D --> E["Text Chunking"]
    E --> F["Sentence Transformer Embeddings"]

    F --> G["FAISS Vector Index"]
    E --> H["BM25 Keyword Index"]

    I["User Question"] --> J["Query Processing"]

    J --> K["Hybrid Retrieval"]
    G --> K
    H --> K

    K --> L["Reciprocal Rank Fusion"]
    L --> M["Top-K Retrieved Evidence"]

    M --> N["Grounded Prompt Construction"]
    N --> O["Groq LLM"]
    O --> P["Generated Answer"]

    P --> Q["Citation Validation"]
    Q --> R["Streamlit Chat Interface"]

    M --> R
```

### How It Works

1. **Document ingestion:** Loads PDF manuals and CSV equipment specifications.
2. **Preprocessing:** Extracts text and preserves document metadata.
3. **Chunking:** Divides extracted content into smaller searchable text segments.
4. **Embeddings:** Converts text chunks into numerical vectors using Sentence Transformers.
5. **FAISS retrieval:** Finds semantically similar document chunks.
6. **BM25 retrieval:** Finds relevant information using keyword matching.
7. **Hybrid retrieval:** Combines the retrieval results using Reciprocal Rank Fusion.
8. **Answer generation:** Sends retrieved evidence and the user's question to the Groq LLM.
9. **Citation validation:** Checks generated source references against retrieved evidence.
10. **User interface:** Displays answers, citations, validation results, and retrieved evidence through Streamlit.

---

## Key Features

- **Multi-format document ingestion:** Supports PDF manuals and CSV specification sheets.
- **Document preprocessing:** Extracts text while retaining source metadata.
- **Text chunking:** Splits documents into manageable searchable segments.
- **Semantic retrieval:** Uses Sentence Transformers and FAISS for similarity-based search.
- **Keyword retrieval:** Uses BM25 for exact terminology and equipment part-number searches.
- **Hybrid retrieval:** Combines semantic and keyword rankings using Reciprocal Rank Fusion.
- **Grounded answer generation:** Uses a Groq-hosted LLM to generate responses from retrieved evidence.
- **Citation validation:** Checks whether generated source references match retrieved document metadata.
- **Abstention handling:** Supports responses when relevant evidence is unavailable.
- **Interactive interface:** Provides a Streamlit-based chat application.
- **Evaluation:** Uses a golden dataset containing 30 evaluation questions.
- **Unit testing:** Includes mocked tests that verify pipeline behaviour without making real LLM API calls.

---

## Application Preview

### 1. Application Overview

The Streamlit interface provides an interactive way to explore industrial equipment specifications, maintenance information, and construction safety procedures.

![Application Overview](screenshots/app_screenshot.png)

### 2. Question and Generated Answer

The assistant retrieves relevant equipment information and generates an evidence-grounded response with source citations.

**Example question:** What is the inspection interval for VALVE-B12?

The application returns the inspection interval from the synthetic equipment specification dataset and validates its source citation.

![Question and Generated Answer](screenshots/question_answer.png)

### 3. Retrieved Source Evidence

The application displays supporting evidence from the knowledge base, including source document names, CSV row numbers, equipment details, and specification information.

![Retrieved Source Evidence](screenshots/retrieved_evidence.png)

### 4. Out-of-Scope Question Handling

The assistant avoids generating unsupported answers when the requested information is unavailable in its knowledge base.

**Example question:** Who won the FIFA World Cup in 2022?

The application responds that it cannot determine the answer from the available documents.

![Out-of-Scope Question Handling](screenshots/out_of_scope.png)

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| User interface | Streamlit |
| LLM provider | Groq |
| LLM model | openai/gpt-oss-120b |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Keyword retrieval | BM25 |
| Ranking fusion | Reciprocal Rank Fusion |
| PDF processing | PyMuPDF |
| Data processing | Pandas |
| Environment variables | python-dotenv |
| Testing | Pytest |
| Semantic comparison | Sentence Transformers |

---

## Project Structure

```text
industrial-spec-sop-rag-assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .env.example
├── .gitignore
│
├── data/
│   └── raw/
│       ├── manuals/
│       │   ├── electrical_safety.pdf
│       │   ├── equipment_maintenance.pdf
│       │   ├── excavation_safety.pdf
│       │   ├── hydraulic_system_reference.pdf
│       │   └── scaffolding_safety.pdf
│       │
│       └── specifications/
│           └── equipment_specs.csv
│
├── eval/
│   ├── golden_eval.json
│   ├── run_evaluation.py
│   └── results/
│       └── evaluation_results.csv
│
├── screenshots/
│   ├── app_screenshot.png
│   ├── question_answer.png
│   ├── retrieved_evidence.png
│   └── out_of_scope.png
│
├── src/
│   ├── config.py
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── csv_loader.py
│   │   ├── pdf_loader.py
│   │   └── document_processor.py
│   │
│   ├── chunking/
│   │   └── text_splitter.py
│   │
│   ├── embeddings/
│   │   └── embedding_model.py
│   │
│   ├── retrieval/
│   │   ├── vector_search.py
│   │   ├── keyword_search.py
│   │   └── hybrid_search.py
│   │
│   ├── generation/
│   │   ├── prompt_template.py
│   │   ├── llm_client.py
│   │   └── rag_pipeline.py
│   │
│   └── utils/
│       └── citations.py
│
└── tests/
    └── test_retrieval.py
```

**Note:** `.env`, `.venv/`, `.pytest_cache/`, and generated `vector_store/` files are excluded from GitHub.

---

## Installation and Setup

### 1. Clone the Repository

```powershell
git clone https://github.com/Sangeetha-KP/industrial-spec-sop-rag-assistant.git

cd industrial-spec-sop-rag-assistant
```

### 2. Create a Virtual Environment

Python 3.12 is recommended.

```powershell
py -3.12 -m venv .venv
```

Activate the environment:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install project dependencies:

```powershell
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create your local `.env` file using the provided example:

```powershell
Copy-Item .env.example .env
```

Open `.env` and add your own Groq API key:

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

Obtain an API key from:

https://console.groq.com/

**Important:**
- Replace the placeholder with your own API key.
- Never upload your real `.env` file to GitHub.
- The current answer-generation pipeline uses Groq. A Gemini API key is not required for this workflow.

---

## Knowledge Base

The project includes PDF documents and a synthetic equipment specification CSV.

### PDF Manuals

Place additional PDF manuals inside:

```text
data/raw/manuals/
```

### Equipment Specifications

Place equipment specification CSV files inside:

```text
data/raw/specifications/
```

The included synthetic equipment dataset contains demonstration examples for equipment such as VALVE-B12 and other sample components.

These values are fictional training data and must not be treated as real equipment ratings.

---

## Running the Application

Start the Streamlit application:

```powershell
python -m streamlit run app.py
```

Open the local application in your browser:

```text
http://localhost:8501
```

Streamlit may select another available port if the default port is already in use. Use the URL displayed in your terminal.

### Example Questions

Try asking:

1. What is the rated pressure of VALVE-B12?
2. What material is used for VALVE-B12?
3. What is the inspection interval of VALVE-B12?
4. What safety precautions should be followed during excavation?
5. What are the scaffold inspection requirements?

The assistant retrieves relevant evidence and displays generated answers with citation-validation information.

---

## Evaluation

The project uses a golden evaluation dataset containing 30 questions divided into three categories.

| Category | Number of Questions |
|---|---:|
| Equipment part-number lookups | 10 |
| SOP and safety questions | 10 |
| Out-of-scope questions | 10 |
| **Total** | **30** |

### Baseline Evaluation Results

The RAG application was evaluated using a benchmark dataset of 30 questions, including equipment specification lookups, SOP-related queries, and out-of-scope questions.

| Metric | Result |
|---|---:|
| Total evaluation questions | 30 |
| Answer/abstention behaviour accuracy | **100% (30/30)** |
| Citation validity | **90% (18/20)** |
| Expected-source coverage | **90% (18/20)** |
| Correct out-of-scope abstentions | **100% (10/10)** |
| Average semantic similarity | 0.5378 |
| Semantic scores above threshold | 15% (3/20) |

*Note: These are results from an earlier successful baseline evaluation run. A subsequent evaluation run experienced Groq API rate-limit errors, so its results are not directly comparable.*

### Understanding the Metrics

- **Behaviour accuracy:** Measures whether the assistant answered or abstained as expected.
- **Citation validity:** Measures whether generated citations match retrieved evidence.
- **Expected-source coverage:** Measures whether the expected source was included in the generated citations.
- **Semantic similarity:** Measures embedding-based textual similarity between generated and reference answers.
- **Correct abstentions:** Measures whether the assistant correctly abstains on questions outside the available knowledge base.

Semantic similarity is not a direct measure of factual correctness. The current average score indicates that answer similarity needs further improvement.

Citation metrics and semantic similarity should also be interpreted in the context of successfully processed answerable questions.

### Run Evaluation

Run a small evaluation first:

```powershell
python -m eval.run_evaluation --limit 2
```

Run the complete evaluation:

```powershell
python -m eval.run_evaluation
```

Detailed evaluation results are saved to:

```text
eval/results/evaluation_results.csv
```

Semantic comparison uses the local Sentence Transformer model and does not require additional Groq calls for semantic scoring. The answer-generation pipeline does make Groq API calls for processed questions.

---

## Unit Testing

The project includes mocked tests to verify important pipeline behaviour without making real LLM API requests.

The current tests cover:

- Valid citation detection.
- Invalid citation detection.
- Empty evidence handling.
- RAG pipeline integration with a mocked LLM.
- RAG pipeline behaviour when no evidence is retrieved.

Run the tests:

```powershell
python -m pytest tests/test_retrieval.py -v
```

**Latest previously verified test result:**

```text
5 passed, 1 warning
```

The warning concerned a deprecated `fitz` API and did not affect the test results.

These tests validate the tested application and pipeline behaviour; they do not replace comprehensive testing of every retrieval component.

---

## Limitations

- Equipment specification values in the demonstration CSV are synthetic.
- The source material includes US OSHA and NIOSH publications and is not a substitute for applicable Indian regulations.
- Citation validation checks source references, not complete factual correctness.
- Semantic similarity does not guarantee numerical or technical accuracy.
- Some answerable questions may fail to produce valid citations.
- The latest evaluation run identified an out-of-scope abstention issue that requires investigation.
- The application depends on the availability and usage limits of the configured LLM API.
- The current evaluation dataset contains only 30 questions and is insufficient to establish production reliability.
- The application is not certified for real-world industrial or safety-critical operations.

---

## Future Improvements

- Improve answer faithfulness and semantic answer matching.
- Investigate and improve out-of-scope abstention behaviour.
- Improve citation generation and PDF page-level source attribution.
- Expand the golden evaluation dataset.
- Integrate RAGAS for deeper RAG evaluation.
- Introduce retrieval confidence and relevance thresholds.
- Expand automated tests for individual retrieval components.
- Add more technical manuals and specification datasets.
- Improve document filtering and Streamlit interface functionality.

---

## Author

**Sangeetha K P**

B.E. – Artificial Intelligence and Machine Learning

Interested in Artificial Intelligence, Machine Learning, Generative AI, and building practical AI applications.

---

## Disclaimer

This project is developed for educational, research, and portfolio demonstration purposes.

It is not a certified industrial safety system. Always consult approved equipment documentation, qualified personnel, applicable regulations, and site-specific safety procedures before making real-world operational decisions.

---

**Built with Python, FAISS, BM25, Sentence Transformers, Groq, and Streamlit.**