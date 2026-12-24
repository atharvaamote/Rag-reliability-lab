# RAG Reliability Lab

A Retrieval-Augmented Generation (RAG) system built using Python, Sentence Transformers, and Google Gemini. This project explores semantic search, document chunking, retrieval evaluation, retrieval optimization, and application reliability.

The goal is to build a RAG application that retrieves relevant information from a document collection and generates grounded answers using an LLM.

---

## Project Overview

The system follows a retrieval-augmented generation pipeline:

1. Load and process documents.
2. Generate embeddings using Sentence Transformers.
3. Split documents into overlapping chunks.
4. Retrieve relevant chunks using cosine similarity.
5. Filter irrelevant results using a similarity threshold.
6. Pass retrieved context to Google Gemini.
7. Generate answers grounded in the retrieved documents.
8. Display answers along with their source documents.

---

## Tech Stack

- Python 3.10
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- Google Gemini API
- Google GenAI SDK
- python-dotenv
- Pickle

---

## Project Structure

```text
rag-reliability-lab/
│
├── data/
│   └── documents/
│       ├── employee_benefits.txt
│       ├── leave_policy.txt
│       ├── refund_policy.txt
│       ├── remote_work_policy.txt
│       └── work_timings.txt
│
├── experiments/
│
├── src/
│   ├── embeddings.py
│   ├── document_embeddings.py
│   ├── chunking.py
│   ├── chunk_embeddings.py
│   ├── baseline_search.py
│   ├── search.py
│   ├── evaluate_retrieval.py
│   ├── compare_retrieval.py
│   └── app.py
│
├── tests/
├── create_documents.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Milestones

### Milestone 1: Semantic Search Engine

- Loaded the Sentence Transformer embedding model.
- Generated 384-dimensional document embeddings.
- Converted text documents into numerical representations.
- Implemented cosine similarity for semantic search.
- Stored document embeddings using Pickle.

### Milestone 2: Basic RAG Application

- Integrated Google Gemini API.
- Connected semantic retrieval with LLM generation.
- Built a context-based prompt.
- Generated answers using retrieved document content.
- Displayed source documents alongside generated answers.

### Milestone 3: RAG Evaluation and Reliability

Implemented retrieval evaluation using:

- Precision
- Recall
- Mean Reciprocal Rank (MRR)

Created a test dataset containing five questions with expected source documents.

Evaluated retrieval performance and introduced similarity threshold filtering to reduce irrelevant results.

### Milestone 4: Advanced Retrieval Optimization

Implemented chunk-based retrieval to improve the relevance of retrieved information.

Key improvements:

- Split documents into sentence-based chunks.
- Implemented overlapping chunks to preserve contextual information.
- Generated embeddings for individual chunks.
- Retrieved the top relevant chunks using cosine similarity.
- Applied a similarity threshold of 0.40.
- Preserved the original document-level retriever as a baseline.

Created a comparison script to evaluate document-level and chunk-level retrieval.

#### Retrieval Comparison

| Metric | Document-Level | Chunk-Level |
|---|---:|---:|
| Average Precision | 0.33 | 0.90 |
| Average Recall | 1.00 | 1.00 |
| Mean Reciprocal Rank | 1.00 | 1.00 |

**Observation:** Chunk-level retrieval achieved higher average precision in the five-query evaluation dataset while maintaining perfect recall and MRR.

Note: This comparison evaluates the current configurations. The baseline and chunk retriever use different retrieval and filtering strategies, so the result does not isolate chunking as the only factor.

### Milestone 5: Production-Ready RAG System

Improved application reliability through input validation and error handling.

Implemented:

- API-key validation before Gemini initialization.
- Empty-query validation.
- Retrieval exception handling.
- Handling of queries with no relevant documents.
- Gemini API exception handling.
- Empty Gemini response handling.

#### Reliability Testing

| Test Scenario | Result |
|---|---|
| Normal question | Passed |
| Empty user input | Passed |
| Unsupported question | Passed |
| Missing API key | Passed |
| Invalid API key | Passed |
| Gemini API unavailable (503) | Passed |
| Simulated retrieval failure | Passed |
| Empty Gemini response handling | Implemented |

The application now handles common failure scenarios without allowing retrieval or generation errors to terminate the normal application flow unexpectedly.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/atharvaamote/Rag-reliability-lab.git

cd rag-reliability-lab
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Gemini API key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Get an API key from:

https://aistudio.google.com/apikey

Do not commit your `.env` file or expose your API key.

---

## Generating Embeddings

Generated `.pkl` files are excluded from Git, so generate them locally after cloning.

### Generate original document embeddings

```bash
python src/document_embeddings.py
```

### Generate chunk embeddings

```bash
python src/chunk_embeddings.py
```

---

## Running the Application

From the project root:

```bash
python src/app.py
```

Example:

```text
Ask a question: Who approves emergency leave?

Answer:
Based on the provided context, emergency leave requires manager approval.

Sources:
- leave_policy.txt
```

---

## Running Evaluation

### Evaluate chunk retrieval

```bash
python src/evaluate_retrieval.py
```

### Compare document-level and chunk-level retrieval

```bash
python src/compare_retrieval.py
```

---

## Current Limitations

- Evaluation dataset contains only five test queries.
- Similarity threshold is manually configured.
- Retrieval uses cosine similarity rather than a vector database.
- Source-level precision is calculated using unique retrieved source documents.
- Chunk and baseline comparison uses different retrieval configurations.
- Application uses a single Gemini model.
- No automated retry mechanism or production monitoring has been implemented.

---

## Future Improvements

- Expand the retrieval evaluation dataset.
- Experiment with different chunk sizes and overlap strategies.
- Improve similarity threshold selection.
- Introduce automated testing.
- Add retry and timeout mechanisms.
- Explore vector databases for scalable retrieval.
- Benchmark different embedding models.
- Build a user-friendly interface.
- Add monitoring and logging.

---

## Author

**Atharva Amote**

GitHub: https://github.com/atharvaamote

---

## Project Status

- [x] Milestone 1: Semantic Search Engine
- [x] Milestone 2: Basic RAG Application
- [x] Milestone 3: RAG Evaluation and Reliability
- [x] Milestone 4: Advanced Retrieval Optimization
- [x] Milestone 5: Production-Ready RAG System
- [ ] Milestone 6: Product and Benchmark Release