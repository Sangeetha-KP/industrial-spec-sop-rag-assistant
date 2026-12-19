# Industrial Spec & SOP RAG Assistant

An AI-powered Retrieval-Augmented Generation (RAG) application that answers questions about industrial equipment specifications, maintenance information, and construction safety procedures using document-grounded evidence.

The application combines **FAISS vector search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and a Groq-powered LLM** to generate answers with source citations.

Users can interact with the assistant through a Streamlit web interface.

---

## Project Overview

Industrial technical information is often spread across PDF manuals, equipment specification sheets, and safety documents. Finding the right information manually can be time-consuming.

This project addresses that problem by building a document-based question-answering assistant that:

- Processes PDF manuals and CSV specification sheets.
- Extracts document text and source metadata.
- Splits documents into searchable chunks.
- Uses hybrid retrieval to find relevant information.
- Generates answers using retrieved evidence.
- Validates citations against retrieved source metadata.
- Abstains when sufficient evidence is unavailable.
- Evaluates answer behaviour using a 30-question golden dataset.

**Important:** This is an educational and portfolio project. Its equipment specification CSV contains synthetic training data. It is not certified for real industrial operations or safety-critical decision-making.

## System Architecture

The Industrial Spec & SOP RAG Assistant follows a Retrieval-Augmented Generation (RAG) architecture that combines semantic vector search and keyword-based retrieval to generate evidence-grounded answers.

```mermaid
flowchart TD
    A["PDF Manuals"] --> C["Document Ingestion"]
    B["CSV Specifications"] --> C

    C --> D["Text Extraction & Preprocessing"]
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


## Key Features

- **Multi-format ingestion:** Supports PDF and CSV documents.
- **Document chunking:** Splits extracted content into manageable text chunks while retaining metadata.
- **Semantic retrieval:** Uses Sentence Transformers embeddings and FAISS.
- **Keyword retrieval:** Uses BM25 for exact terminology and part-number searches.
- **Hybrid retrieval:** Combines vector and keyword rankings using Reciprocal Rank Fusion.
- **Grounded generation:** Uses a Groq-hosted language model to answer from retrieved evidence.
- **Citation validation:** Checks whether generated source references match retrieved document metadata.
- **Abstention handling:** Supports responses when relevant evidence is unavailable.
- **Interactive interface:** Provides a Streamlit chat application.
- **Evaluation:** Uses a 30-question golden dataset and local semantic similarity scoring.
- **Unit testing:** Includes mocked LLM tests that run without paid inference calls.

## System Architecture

```text
                 USER QUESTION
                       |
                       v
              STREAMLIT INTERFACE
                       |
                       v
                 RAG PIPELINE
                       |
                       v
              HYBRID RETRIEVAL
                 /         \
                /           \
        FAISS VECTOR       BM25 KEYWORD
           SEARCH             SEARCH
                \           /
                 \         /
                       |
                       v
             RECIPROCAL RANK FUSION
                       |
                       v
              RETRIEVED EVIDENCE
                       |
                       v
                 GROQ LLM
                       |
                       v
              GROUNDED ANSWER
                       |
                       v
             CITATION VALIDATION
                       |
                       v
             FINAL RESPONSE
```

### Document Processing Workflow

```text
PDF Manuals + CSV Specifications
               |
               v
       Document Ingestion
               |
               v
       Text Extraction
               |
               v
       Metadata Preservation
               |
               v
        Text Chunking
               |
               v
       Sentence Embeddings
               |
               v
        FAISS + BM25
               |
               v
       Hybrid Retrieval
```

## Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| User interface | Streamlit |
| LLM provider | Groq |
| LLM model used | openai/gpt-oss-120b |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Vector search | FAISS |
| Keyword retrieval | BM25 |
| Ranking fusion | Reciprocal Rank Fusion |
| PDF processing | PyMuPDF |
| Data processing | Pandas |
| Semantic comparison | Sentence Transformers |
| Testing | Pytest |
| Environment management | Python venv and python-dotenv |

## Project Structure

```text
industrial-spec-sop-rag-assistant/
│
├── app.py
├── requirements.txt
├── README.md
├── .env
├── .env.example
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── manuals/
│   │   └── specifications/
│   └── processed/
│
├── eval/
│   ├── golden_eval.json
│   ├── run_evaluation.py
│   └── results/
│       └── evaluation_results.csv
│
├── src/
│   ├── ingestion/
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
│   ├── utils/
│   │   └── citations.py
│   │
│   └── config.py
│
├── tests/
│   └── test_retrieval.py
│
└── vector_store/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/industrial-spec-sop-rag-assistant.git

cd industrial-spec-sop-rag-assistant
```

Replace `YOUR_USERNAME` with your GitHub username.

### 2. Create a virtual environment

Python 3.12 is recommended.

Windows PowerShell:

```powershell
py -3.12 -m venv .venv

.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip

pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file in the project root.

Add:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Obtain an API key through the Groq developer console:

https://console.groq.com/

Never commit your real `.env` file or API key to GitHub.

### 5. Prepare the knowledge base

Place PDF manuals inside:

```text
data/raw/manuals/
```

Place equipment CSV specifications inside:

```text
data/raw/specifications/
```

The project includes a synthetic equipment specification dataset for demonstration and evaluation.

Ensure the evaluation dataset is available at:

```text
eval/golden_eval.json
```

## Running the Application

Start the Streamlit application:

```powershell
python -m streamlit run app.py
```

Open the local application:

http://localhost:8501

### Example Questions

Try asking:

1. What is the rated pressure of VALVE-B12?
2. What material is used for VALVE-B12?
3. What is the inspection interval of VALVE-B12?
4. What safety precautions should be followed during excavation?
5. What are the scaffold inspection requirements?

The assistant retrieves relevant evidence and displays the generated answer with citation-validation information.

## Evaluation

The project uses a golden evaluation dataset containing 30 questions:

| Category | Questions |
|---|---:|
| Equipment part-number lookups | 10 |
| SOP and safety questions | 10 |
| Out-of-scope questions | 10 |
| **Total** | **30** |

### Evaluation Results

Results from the completed evaluation run:

| Metric | Result |
|---|---:|
| Total evaluation questions | 30 |
| Answer/abstention behaviour accuracy | 100% (30/30) |
| Answerable questions | 20 |
| Citation validity | 90% (18/20) |
| Expected-source coverage | 90% (18/20) |
| Average semantic similarity | 0.5378 |
| Semantic scores above 0.75 | 15% (3/20) |
| Correct out-of-scope abstentions | 100% (10/10) |

### Understanding the Results

- **Behaviour accuracy:** Measures whether the assistant answered or abstained as expected.
- **Citation validity:** Measures whether citations match retrieved evidence.
- **Expected-source coverage:** Measures whether the expected source was cited.
- **Semantic similarity:** Measures embedding similarity between generated answers and reference answers.

Semantic similarity is not a direct measure of factual correctness. The current average score of 0.5378 indicates that answer similarity needs further improvement.

The evaluation also identified two answerable questions without valid citations. These should be investigated in future improvements.

### Run Evaluation

Evaluate two questions first:

```powershell
python -m eval.run_evaluation --limit 2
```

Run the complete evaluation:

```powershell
python -m eval.run_evaluation
```

The detailed results are saved to:

```text
eval/results/evaluation_results.csv
```

Semantic comparison uses the local Sentence Transformer model and does not require additional Groq calls.

## Unit Testing

The project includes mocked unit tests to verify important components without making real LLM API requests.

Current tests cover:

- Valid citation detection.
- Fabricated citation detection.
- Empty evidence handling.
- RAG pipeline integration with a mocked LLM.
- RAG pipeline behaviour when no evidence is retrieved.

Run:

```powershell
python -m pytest tests/test_retrieval.py -v
```

Latest verified result:

```text
5 passed, 1 warning
```

The warning concerns a deprecated `fitz` API and does not affect the test results.

## Limitations

- Equipment specification values in the demonstration CSV are synthetic.
- The source material includes US OSHA and NIOSH publications and should not be interpreted as a substitute for applicable Indian regulations.
- Citation validation checks source references, not complete factual correctness.
- Semantic similarity does not guarantee numerical or technical accuracy.
- Some answerable questions may fail to produce citations.
- The application depends on the availability and usage limits of the configured LLM API.
- The current evaluation dataset contains only 30 questions and is not sufficient to establish production reliability.

## Future Improvements

- Improve answer faithfulness and semantic answer matching.
- Integrate RAGAS for deeper RAG evaluation.
- Improve citation generation and PDF page-level source attribution.
- Add more technical manuals and specification datasets.
- Introduce retrieval confidence and relevance thresholds.
- Expand automated tests for individual retrieval components.
- Improve Streamlit interface design and document filtering.
- Add support for additional document formats.

## Author

**Sangeetha K P**

B.E. – Artificial Intelligence and Machine Learning

Interested in Artificial Intelligence, Machine Learning, Generative AI, and building practical AI applications.

## Disclaimer

This project is developed for educational, research, and portfolio demonstration purposes. It is not a certified industrial safety system. Always consult approved equipment documentation, qualified personnel, applicable regulations, and site-specific safety procedures before making real-world operational decisions.

---

**Built with Python, FAISS, BM25, Sentence Transformers, Groq, and Streamlit.**

## Application Preview

![Industrial Spec & SOP RAG Assistant](screenshots/app_screenshot.png)

### 2. Question and Generated Answer

The assistant retrieves relevant equipment specifications and generates an evidence-grounded response with source citations.

![Question and Generated Answer](screenshots/question_answer.png)

**Example:** The assistant identifies a 30-day inspection interval for VALVE-B12 using the equipment specification dataset.

### 3. Retrieved Source Evidence

The application displays retrieved documents, including source names, CSV row numbers, equipment details, and supporting information used to generate the answer.

![Retrieved Source Evidence](screenshots/retrieved_evidence.png)

### 4. Out-of-Scope Question Handling

The assistant avoids generating unsupported answers when a question cannot be answered using the available knowledge base.

![Out-of-Scope Question Handling](screenshots/out_of_scope.png)

**Example:** When asked about the FIFA World Cup, the assistant correctly responds that it cannot determine the answer from the available documents.