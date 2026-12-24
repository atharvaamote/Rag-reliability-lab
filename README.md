# RAG Reliability Lab

A hands-on project focused on building, evaluating, and improving a Retrieval-Augmented Generation (RAG) system using Python, semantic search, embeddings, chunking, and Google's Gemini API.

The goal is not just to build a RAG chatbot, but to understand how retrieval quality affects the accuracy and reliability of generated answers.

## Project Overview

This project uses a collection of sample company documents to answer questions about employee policies, benefits, refunds, working hours, and remote work.

The system retrieves relevant information from the documents and passes it to Gemini to generate a grounded answer.

## Architecture

```text
User Query
    |
    v
Query Embedding
    |
    v
Chunk-Based Retrieval
    |
    v
Cosine Similarity
    |
    v
Similarity Threshold Filtering
    |
    v
Top Relevant Chunks
    |
    v
Context Construction
    |
    v
Google Gemini API
    |
    v
Generated Answer + Sources
```

## Technologies Used

- Python 3.10
- Sentence Transformers
- all-MiniLM-L6-v2
- NumPy
- Google Gemini API
- Google GenAI SDK
- python-dotenv
- Pickle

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
│
├── create_documents.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Milestones

### Milestone 1: Semantic Search Engine

- Loaded the Sentence Transformer embedding model.
- Generated vector embeddings using all-MiniLM-L6-v2.
- Converted company documents into numerical representations.
- Implemented cosine similarity to compare queries against documents.
- Stored generated document embeddings using Pickle.

### Milestone 2: Basic RAG Application

- Integrated the Google Gemini API.
- Implemented query-based document retrieval.
- Constructed context from retrieved documents.
- Generated answers using retrieved context.
- Added source attribution.
- Implemented fallback handling when no relevant documents are found.

### Milestone 3: RAG Evaluation and Reliability

Implemented retrieval evaluation using:

- Precision
- Recall
- Mean Reciprocal Rank (MRR)

Additional improvements:

- Introduced similarity threshold filtering.
- Tested unsupported queries.
- Prevented the application from generating answers when relevant documents could not be retrieved.

### Milestone 4: Advanced Retrieval Optimization

Introduced chunk-based retrieval to improve how relevant information is identified.

**Chunking**

- Split documents into smaller sentence-based chunks.
- Combined sentences into chunks.
- Added overlapping chunks to preserve context between adjacent chunks.
- Maintained metadata for each chunk, including its ID and original source filename.

**Chunk Embeddings**

- Generated individual embeddings for every chunk.
- Stored chunk text, source information, IDs, and embeddings.
- Saved the generated embeddings using Pickle.

**Chunk-Based Retrieval**

- Compared query embeddings against individual chunk embeddings.
- Ranked chunks using cosine similarity.
- Applied a similarity threshold of 0.40.
- Retrieved the top relevant chunks.

**Baseline Comparison**

Compared original document-level retrieval against chunk-level retrieval using the same five test questions.

## Retrieval Evaluation

Evaluation was performed using five test queries covering:

1. Employee benefits
2. Paid leave
3. Remote work
4. Working hours
5. Refund processing time

### Document-Level vs Chunk-Level Retrieval

| Metric | Document-Level | Chunk-Level |
|---|---:|---:|
| Average Precision | 0.33 | 0.90 |
| Average Recall | 1.00 | 1.00 |
| Mean Reciprocal Rank | 1.00 | 1.00 |

**Observations**

- Document-level retrieval returned three documents for each query, including irrelevant sources.
- Chunk-level retrieval reduced irrelevant source retrieval.
- Both approaches successfully retrieved the expected source for all five queries.
- Chunk-level retrieval achieved higher average precision while maintaining recall and MRR.

### Overlapping Chunk Experiment

Overlapping chunks were introduced to preserve contextual information between adjacent chunks.

The evaluation results remained unchanged:

| Metric | Before Overlap | After Overlap |
|---|---:|---:|
| Average Precision | 0.90 | 0.90 |
| Average Recall | 1.00 | 1.00 |
| MRR | 1.00 | 1.00 |

Overlap did not produce a measurable improvement on the current test set.

**Note:** These results are based on a small five-query evaluation dataset and should not be interpreted as proof of general retrieval performance.

Precision is calculated at the unique-source level, while MRR uses the rank of the first relevant retrieved result.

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

### 4. Configure Gemini API

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Obtain an API key from Google AI Studio:

https://aistudio.google.com/apikey

Never commit your `.env` file or expose your API key.

### 5. Run the application

```bash
python src/app.py
```

## Running Individual Components

Generate document embeddings:

```bash
python src/document_embeddings.py
```

Generate chunks:

```bash
python src/chunking.py
```

Generate chunk embeddings:

```bash
python src/chunk_embeddings.py
```

Test chunk retrieval:

```bash
python src/search.py
```

Evaluate retrieval:

```bash
python src/evaluate_retrieval.py
```

Compare document-level and chunk-level retrieval:

```bash
python src/compare_retrieval.py
```

## Current Limitations

- Evaluation currently uses only five test queries.
- Chunking uses a simple sentence-based strategy.
- Chunk size and overlap are fixed.
- Retrieval uses cosine similarity rather than a dedicated vector database.
- The similarity threshold requires further testing.
- Retrieval quality may vary with more complex or ambiguous queries.

## Future Improvements

- Experiment with different chunk sizes and overlap strategies.
- Expand the retrieval evaluation dataset.
- Optimize similarity threshold selection.
- Explore hybrid search using keyword and semantic retrieval.
- Investigate reranking techniques.
- Improve handling of unsupported and ambiguous queries.
- Benchmark retrieval performance on larger document collections.

## Project Goal

The long-term goal is to develop a reliable and measurable RAG system, moving beyond basic retrieval and generation toward more advanced retrieval optimization, evaluation, and production readiness.