# RAG Reliability Lab

A Retrieval-Augmented Generation (RAG) application built to explore, evaluate, and improve retrieval quality, answer reliability, and system behavior.

The project implements a complete RAG pipeline using semantic search, chunk-based retrieval, sentence embeddings, and Google's Gemini API.

## Project Overview

The system answers questions using a collection of company policy documents.

**Technology Stack**
- Python
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- Google Gemini API
- python-dotenv
- Pickle

## Architecture

```text
User Query
    |
    v
Query Embedding
    |
    v
Semantic Retrieval
    |
    v
Similarity Filtering
    |
    v
Relevant Context
    |
    v
Gemini LLM
    |
    v
Generated Answer + Sources
```

If no relevant documents are retrieved, the system returns an insufficient-information response instead of generating an answer from unrelated context.

## Project Structure

```text
rag-reliability-lab/
|
├── data/
│   └── documents/
│
├── experiments/
│
├── src/
│   ├── app.py
│   ├── embeddings.py
│   ├── document_embeddings.py
│   ├── chunking.py
│   ├── chunk_embeddings.py
│   ├── search.py
│   ├── baseline_search.py
│   ├── evaluate_retrieval.py
│   └── compare_retrieval.py
│
├── tests/
├── create_documents.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Milestones

### Milestone 1: Semantic Search Engine

- Created sample company policy documents.
- Generated embeddings using Sentence Transformers.
- Used the all-MiniLM-L6-v2 embedding model.
- Implemented cosine similarity for semantic retrieval.
- Stored document embeddings using Pickle.

### Milestone 2: Basic RAG Application

- Integrated Google Gemini API.
- Implemented context construction from retrieved documents.
- Generated answers using retrieved context.
- Displayed source documents alongside answers.
- Implemented an insufficient-information response for unsupported queries.

### Milestone 3: RAG Evaluation & Reliability

Implemented retrieval evaluation using:

- Precision
- Recall
- Mean Reciprocal Rank (MRR)

Also tested similarity thresholds and unsupported queries to reduce irrelevant retrieval.

### Milestone 4: Advanced Retrieval Optimization

- Implemented sentence-based chunking.
- Added overlapping chunks to preserve contextual continuity.
- Generated embeddings for individual chunks.
- Implemented chunk-level semantic retrieval.
- Compared chunk-level retrieval against document-level retrieval.

### Milestone 5: Production-Ready RAG System

Improved application reliability through:

- API key validation.
- Empty query handling.
- Retrieval error handling.
- Gemini API error handling.
- Empty model response handling.
- Unsupported question handling.
- Source attribution.

### Milestone 6: Product & Benchmark Release

Created a 20-question retrieval benchmark covering five policy documents.

Evaluated:
- Document-level retrieval.
- Chunk-level retrieval.
- Retrieval precision, recall, and MRR.
- Average retrieval latency.
- Supported and unsupported queries.

The similarity threshold was adjusted from `0.40` to `0.45` to reduce irrelevant retrieval while preserving the benchmark's supported-query performance.

## Benchmark Results

### 1. Retrieval Evaluation

Final chunk-level retrieval results across 20 benchmark questions:

| Metric | Result |
|---|---:|
| Average Precision | 1.00 |
| Average Recall | 1.00 |
| Mean Reciprocal Rank | 1.00 |

### 2. Document-Level vs Chunk-Level Retrieval

| Metric | Document-Level | Chunk-Level |
|---|---:|---:|
| Average Precision | 0.33 | **1.00** |
| Average Recall | 1.00 | **1.00** |
| MRR | 1.00 | **1.00** |
| Average Latency | 12.96 ms | 14.13 ms |

**Observations**

- Chunk-level retrieval achieved higher precision by returning fewer irrelevant documents.
- Both approaches successfully retrieved the expected source for all 20 benchmark questions.
- Both approaches achieved an MRR of 1.00.
- Chunk-level retrieval was approximately 1.17 ms slower on average.
- The latency difference was small in this local experiment.

**Benchmark Methodology and Limitations**

- The benchmark contains 20 questions across five sample documents.
- Precision is calculated using unique retrieved source filenames.
- Recall measures whether the expected source was retrieved.
- MRR measures the rank of the first relevant retrieved chunk or document.
- Latency measures retrieval execution time, including query embedding and similarity computation, but excludes model initialization and Gemini generation.
- The comparison uses the existing configurations: document-level retrieval returns its top three results, while chunk-level retrieval applies a similarity threshold of 0.45 and returns up to three results.
- These results represent a small local benchmark and should not be interpreted as production-scale performance guarantees.

### 3. Unsupported Query Testing

Tested questions that were not covered by the source documents, including:

- Does the company provide maternity leave?
- What is the company's pension policy?
- Does the company provide relocation assistance?
- How many sick leaves are available?

The system returned:

```text
Answer:
I don't have enough information to answer that.

Sources:
No relevant documents found.
```

This helps prevent unsupported answers when retrieval finds no sufficiently relevant information.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/atharvaamote/Rag-reliability-lab.git
cd Rag-reliability-lab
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

### 4. Configure Gemini API Key

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Obtain an API key from Google AI Studio.

Do not commit your `.env` file or expose your API key.

### 5. Generate document embeddings

```bash
python src/document_embeddings.py
```

### 6. Generate chunk embeddings

```bash
python src/chunk_embeddings.py
```

This generates the chunk embedding data required by the retrieval system.

### 7. Run the application

```bash
python src/app.py
```

Enter a question when prompted.

## Running Evaluations

Evaluate chunk-level retrieval:

```bash
python src/evaluate_retrieval.py
```

Compare document-level and chunk-level retrieval:

```bash
python src/compare_retrieval.py
```

## Key Learnings

Through this project, I explored:

- Semantic search and vector embeddings.
- Cosine similarity.
- Document chunking and overlap.
- Retrieval evaluation metrics.
- Retrieval threshold tuning.
- Context construction for LLMs.
- Grounded answer generation.
- Unsupported query handling.
- API error handling.
- Benchmarking retrieval quality and latency.

## Future Improvements

- Hybrid search using keyword and semantic retrieval.
- Reranking retrieved chunks.
- Larger and more diverse evaluation datasets.
- Automated regression testing.
- Better latency benchmarking with warm-up runs and repeated measurements.
- Improved retrieval monitoring and observability.

## Author

Developed as a hands-on project to understand and improve the reliability of Retrieval-Augmented Generation systems.