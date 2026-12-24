# RAG Reliability Lab

RAG Reliability Lab is an experimental Retrieval-Augmented Generation (RAG) system built to explore how Large Language Models can retrieve information from external documents before generating answers.

It combines semantic search, vector embeddings, cosine similarity, and Google's Gemini API to generate answers grounded in retrieved document content.

The system uses Sentence Transformers to convert documents and user queries into numerical embeddings. It compares these embeddings using cosine similarity, retrieves the most relevant documents, and passes their content to Gemini for answer generation.

The project also includes a retrieval evaluation module that measures retrieval performance using Precision@K, Recall@K, and Mean Reciprocal Rank (MRR).

The current implementation is a local, document-based RAG prototype built using Python without a vector database or an external orchestration framework.

## What the system does

At a high level, the application:

1. Creates a collection of sample text documents.
2. Loads the documents and converts their content into vector embeddings.
3. Stores document text and embeddings for reuse.
4. Converts a user's question into an embedding.
5. Calculates cosine similarity between the query and stored document embeddings.
6. Retrieves the top-K most similar documents.
7. Constructs a prompt using the retrieved document content.
8. Sends the prompt to Gemini for answer generation.
9. Displays the generated answer along with the retrieved source filenames.
10. Evaluates retrieval performance using predefined test cases.

## System Architecture

The RAG pipeline connects semantic retrieval with an LLM to generate answers using external document context.

```mermaid
flowchart TD
    A["User Question"] --> B["Query Embedding"]
    B --> C["Semantic Retrieval"]
    C --> D["Cosine Similarity"]
    D --> E["Top-K Documents"]
    E --> F["Context Construction"]
    F --> G["Prompt Building"]
    G --> H["Gemini API"]
    H --> I["Generated Answer"]
    I --> J["Source Attribution"]
```

## How the system works

### 1. Document Creation

`create_documents.py`

This script creates the sample text documents used by the RAG application.

The current dataset contains five documents:

- `leave_policy.txt`
- `refund_policy.txt`
- `employee_benefits.txt`
- `work_timings.txt`
- `remote_work_policy.txt`

These documents contain sample company policies and employee information.

The script creates the `data/documents/` directory and writes the document contents into individual text files.

### 2. Embedding Generation

`src/embeddings.py`

This file demonstrates how the Sentence Transformer embedding model works.

The project uses:

`sentence-transformers/all-MiniLM-L6-v2`

The model converts text into a 384-dimensional numerical vector.

For example:

**Input:**

```text
Employees receive 20 paid leaves annually.
```

**Output:**

```text
[0.02, -0.04, 0.13, ...]
```

The generated vector represents the semantic meaning of the input text.

### 3. Document Embedding Storage

`src/document_embeddings.py`

This module generates and stores embeddings for the document collection.

Its workflow:

1. Loads the Sentence Transformer model.
2. Finds all `.txt` files inside `data/documents/`.
3. Reads each document's text.
4. Generates an embedding for each document.
5. Stores the original text and corresponding embedding in a dictionary.
6. Serializes the dictionary using Python's `pickle` module.

The resulting file is:

`document_embeddings.pkl`

Each document is stored with:

- Document filename
- Original document text
- Corresponding embedding

The embeddings can be reused during retrieval without generating them again every time the application runs.

Run this module again whenever source documents are added, modified, or removed.

### 4. Semantic Retrieval

`src/search.py`

This module implements the document retrieval mechanism.

It loads the previously generated document embeddings and exposes a reusable function:

`retrieve_documents(query, top_k=3)`

The retrieval process works as follows:

1. Converts the user's query into an embedding using the same Sentence Transformer model.
2. Compares the query embedding against every stored document embedding.
3. Calculates cosine similarity between the vectors.
4. Stores the similarity score alongside each document's filename and text.
5. Sorts the documents by similarity in descending order.
6. Returns the top-K documents.

Cosine similarity measures the similarity between two vectors based on the angle between them.

The formula is:

$$
\text{Similarity}(A,B) =
\frac{A \cdot B}{\|A\| \times \|B\|}
$$

A higher score indicates greater semantic similarity between the query and document embeddings.

The retrieval function returns the following information for each retrieved document:

- `filename`: Name of the document.
- `text`: Original document content.
- `score`: Calculated cosine similarity score.

This makes the retrieval functionality reusable by other modules.

### 5. RAG Application and Answer Generation

`app.py`

This file connects semantic retrieval with the Gemini API.

The application follows these steps:

1. Accepts a question from the user.
2. Calls `retrieve_documents()` to obtain the top three documents.
3. Extracts the original text from the retrieved documents.
4. Combines the retrieved text into a context string.
5. Constructs a prompt containing the context and user question.
6. Sends the prompt to Google's Gemini API.
7. Displays the generated answer and the filenames of the retrieved sources.

The prompt instructs Gemini to answer using only the provided context.

If the information is unavailable in the retrieved context, the model is instructed to respond that there is insufficient information to answer the question.

The current implementation uses `gemini-3.5-flash-lite` for answer generation.

### 6. Retrieval Evaluation

`evaluate_retrieval.py`

This module evaluates the retrieval component independently of answer generation.

It contains predefined test questions with their expected relevant document filenames.

For each test case, it:

1. Retrieves the top-K documents.
2. Compares the retrieved filenames against the expected relevant documents.
3. Calculates Precision@K.
4. Calculates Recall@K.
5. Calculates Reciprocal Rank.
6. Aggregates the results to calculate average Precision@K, average Recall@K, and Mean Reciprocal Rank.

#### Evaluation Metrics

| Metric | Purpose |
|---|---|
| Precision@K | Measures the proportion of retrieved documents that are relevant. |
| Recall@K | Measures the proportion of expected relevant documents that were retrieved. |
| MRR | Measures how highly the first relevant document appears in the ranked results. |

These metrics establish a baseline for identifying retrieval weaknesses and measuring improvements.

## Project Structure

```text
rag-reliability-lab/
|
|-- app.py                       # Main RAG application
|-- create_documents.py          # Creates sample text documents
|-- evaluate_retrieval.py        # Retrieval evaluation and metrics
|-- requirements.txt             # Python dependencies
|-- README.md                    # Project documentation
|-- .gitignore                   # Excluded files
|
|-- data/
|   `-- documents/
|       |-- leave_policy.txt
|       |-- refund_policy.txt
|       |-- employee_benefits.txt
|       |-- work_timings.txt
|       `-- remote_work_policy.txt
|
`-- src/
    |-- embeddings.py             # Embedding model demonstration
    |-- document_embeddings.py    # Document embedding generation
    `-- search.py                 # Cosine similarity and retrieval
```

**Generated file:**

`document_embeddings.pkl` is generated locally when document embeddings are created. It is excluded from version control and must be regenerated when setting up the project.

## Data and Storage

The current dataset consists of five sample company-policy documents stored as individual text files.

The document embedding process stores the original document content and its corresponding vector representation in a Python dictionary.

The dictionary is serialized using Pickle and saved as `document_embeddings.pkl`.

This approach allows the application to reuse previously generated embeddings without repeatedly processing the source documents.

The current implementation uses local file storage rather than an external vector database.

## Installation

The project uses Python 3.10.

### 1. Clone the repository

```powershell
git clone https://github.com/atharvaamote/Rag-reliability-lab.git

cd Rag-reliability-lab
```

### 2. Create a virtual environment

```powershell
python -m venv venv
```

Activate the environment:

```powershell
venv\Scripts\activate
```

### 3. Install dependencies

```powershell
pip install -r requirements.txt
```

## Gemini API Configuration

The application uses Google's Gemini API for answer generation.

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_api_key_here
```

Obtain an API key from [Google AI Studio](https://aistudio.google.com/apikey).

The application loads the API key using `python-dotenv`.

**Important:** Never commit your API key or `.env` file to the repository.

## Running the Application

### 1. Generate sample documents

```powershell
python create_documents.py
```

This creates the sample documents inside `data/documents/`.

### 2. Generate document embeddings

```powershell
python src/document_embeddings.py
```

This generates embeddings for the documents and saves them in `document_embeddings.pkl`.

Run this step whenever the source documents change.

### 3. Run the RAG application

```powershell
python app.py
```

Enter a question when prompted.

The application retrieves relevant documents, sends their content to Gemini, and displays the generated answer along with the retrieved source filenames.

### 4. Run retrieval evaluation

```powershell
python evaluate_retrieval.py
```

This evaluates retrieval performance using predefined test cases and prints Precision@3, Recall@3, and MRR results.

## Current Implementation and Limitations

- The system uses whole-document embeddings rather than chunk-based embeddings.
- Document embeddings are stored locally using Python Pickle.
- Retrieval uses a manual cosine similarity implementation with NumPy.
- Every stored document is compared against the query.
- There is no vector database or approximate nearest-neighbour index.
- The application retrieves a fixed top-K number of documents, currently three by default.
- Similarity scores indicate semantic similarity, not factual correctness or answer confidence.
- The prompt instructs Gemini to use only the retrieved context, but prompt instructions alone cannot guarantee that every generated statement is grounded.
- Source attribution currently displays retrieved filenames; it does not identify the exact passages supporting each answer.
- The evaluation module measures retrieval quality using predefined expected-document labels. It does not yet evaluate answer faithfulness or answer relevance.
- The current dataset consists of five sample company-policy documents and is intended for experimentation.

## Development Roadmap

| Milestone | Focus | Status |
|---|---|---|
| M1 | Semantic Search Engine | Completed |
| M2 | Basic RAG Application | Completed |
| M3 | RAG Evaluation & Reliability | In Progress |
| M4 | Advanced Retrieval Optimization | Planned |
| M5 | Production-Ready RAG System | Planned |
| M6 | Product & Benchmark Release | Planned |

## Project Objective

The objective of RAG Reliability Lab is to understand and improve the reliability of Retrieval-Augmented Generation systems through practical implementation.

The project is being developed incrementally, with emphasis on:

- Understanding the retrieval process.
- Measuring retrieval performance.
- Identifying retrieval failure cases.
- Reducing irrelevant context.
- Improving the quality of generated answers.
- Evaluating the reliability of RAG systems.

The long-term goal is to develop a more robust RAG application through systematic experimentation, evaluation, and optimization.

---

**Built as a hands-on exploration of semantic search, Retrieval-Augmented Generation, and AI system reliability.**