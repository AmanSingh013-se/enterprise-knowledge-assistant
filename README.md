# Enterprise Knowledge Assistant

An LLM-powered Retrieval-Augmented Generation (RAG) application that answers employee queries using information retrieved from an enterprise knowledge base. Built using Python, Sentence Transformers, Qdrant Cloud, and the Groq API.

## 1. Project Overview

Organizations maintain information about employee benefits, leave policies, reimbursements, workplace policies, and other internal processes.

Finding relevant information across these documents can be time-consuming.

This project implements a Retrieval-Augmented Generation (RAG) pipeline that retrieves relevant information from an enterprise knowledge base and uses an LLM to generate context-based answers.

The application demonstrates:

- Text embedding generation using Sentence Transformers.
- Vector storage and semantic search using Qdrant.
- Metadata-based filtering.
- Retrieval of relevant knowledge documents.
- Context-based answer generation using an LLM.

## 2. Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Sentence Transformers | Generates text embeddings |
| all-MiniLM-L6-v2 | Embedding model |
| Qdrant Cloud | Vector database |
| Groq API | LLM inference |
| GPT-OSS-120B | Configured LLM |
| Pydantic / JSON | Structured data handling |
| python-dotenv | Environment variable management |
| uv | Python dependency management |

## 3. Project Architecture

The application consists of two major stages:

**Knowledge Ingestion**

1. Load enterprise documents from `knowledge.json`.
2. Validate document structure and metadata.
3. Generate embeddings using Sentence Transformers.
4. Create Qdrant points containing vectors, IDs, and payloads.
5. Upload the points to the Qdrant collection.

**Query Processing**

1. Receive a user question.
2. Convert the question into an embedding.
3. Perform semantic search in Qdrant.
4. Apply metadata filters to retrieve relevant documents.
5. Combine retrieved documents into context.
6. Send the question and context to the Groq LLM.
7. Generate a response based on the retrieved information.

## 4. Project Structure

```text
enterprise-knowledge-assistant/
│
├── main.py
├── knowledge.json
├── pyproject.toml
├── uv.lock
├── .python-version
├── README.md
│
└── src/
    └── enterprise_knowledge_assistant/
        └── __init__.py
```

- `main.py`: Contains the complete RAG pipeline, embedding generation, Qdrant operations, metadata filtering, and LLM integration.
- `knowledge.json`: Contains sample enterprise knowledge documents and metadata.
- `pyproject.toml`: Defines project dependencies and configuration.
- `uv.lock`: Maintains locked dependency versions.
- `src/`: Contains the Python package scaffold.

## 5. How It Works

### Step 1: Initialize the Environment

The application loads API credentials from environment variables using `python-dotenv`.

Required credentials:

- `QDRANT_URL`
- `QDRANT_API_KEY`
- `GROQ_API_KEY`

### Step 2: Load the Embedding Model

The application uses `all-MiniLM-L6-v2` from Sentence Transformers.

The model converts textual information into 384-dimensional numerical vectors called embeddings.

These vectors capture semantic information and enable similarity-based retrieval.

### Step 3: Connect to Qdrant

The application connects to Qdrant Cloud using the configured endpoint and API key.

A collection named `knowledge_filter` is used to store the knowledge base.

The collection is configured with:

- Vector dimension: 384
- Distance metric: Cosine similarity

### Step 4: Create Payload Indexes

Payload indexes are created for:

- `category`: Identifies the type of document.
- `is_active`: Indicates whether a document is active.

These indexes support efficient metadata-based filtering.

### Step 5: Load and Validate Knowledge Documents

The application reads `knowledge.json` and validates the document structure.

Each document contains:

- `text`: Actual knowledge content.
- `category`: Document category.
- `is_active`: Document status.

### Step 6: Generate Embeddings

The text content from all documents is extracted and passed to the Sentence Transformer model.

Each document is converted into a 384-dimensional embedding.

### Step 7: Store Documents in Qdrant

Each document is represented as a Qdrant point containing:

- Unique ID generated using UUID5.
- Embedding vector.
- Payload containing original text and metadata.

The points are uploaded using Qdrant's `upsert()` operation.

### Step 8: Perform Semantic Search

When a question is received, the application converts it into an embedding using the same Sentence Transformer model.

Qdrant compares the query embedding with stored vectors using cosine similarity and retrieves the most relevant documents.

The number of results is controlled through the `top_k` parameter.

### Step 9: Apply Metadata Filtering

The application supports filtered semantic search.

For example, a reimbursement query can be restricted to documents where:

- `category` = `reimbursement`
- `is_active` = `true`

This combines semantic retrieval with structured metadata filtering.

### Step 10: Generate Answers Using the LLM

The retrieved document content is combined into a context string.

The application sends the context and original question to the Groq API using the configured GPT-OSS-120B model.

The prompt instructs the LLM to:

- Answer using only the provided context.
- Avoid inventing information.
- Return an appropriate response when the information is unavailable.
- Keep answers concise.

The generated response is displayed as the final answer.

## 6. Execution Flow

```text
Application Start
       |
       v
Load Environment Variables
       |
       v
Initialize Embedding Model
       |
       v
Connect to Qdrant Cloud
       |
       v
Create / Validate Collection
       |
       v
Create Payload Indexes
       |
       v
Load knowledge.json
       |
       v
Validate Documents
       |
       v
Generate Document Embeddings
       |
       v
Create Qdrant Points
       |
       v
Upload Points to Qdrant
       |
       v
Receive User Question
       |
       v
Generate Query Embedding
       |
       v
Semantic Search + Metadata Filtering
       |
       v
Retrieve Relevant Documents
       |
       v
Combine Retrieved Documents as Context
       |
       v
Send Question + Context to Groq LLM
       |
       v
Generate Context-Based Answer
       |
       v
Display Final Response
```

## 7. Installation and Execution

### Prerequisites

- Python 3.14 or compatible Python environment.
- Qdrant Cloud account.
- Groq API key.
- uv package manager.

### Step 1: Clone the Repository

```bash
git clone https://github.com/AmanSingh013-se/enterprise-knowledge-assistant.git

cd enterprise-knowledge-assistant
```

### Step 2: Create a Virtual Environment

```bash
uv venv
```

Activate the environment in PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```bash
uv sync
```

### Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```env
QDRANT_URL=your_qdrant_cloud_url
QDRANT_API_KEY=your_qdrant_api_key
GROQ_API_KEY=your_groq_api_key
```

Never commit API keys or the `.env` file to GitHub.

### Step 5: Configure the Knowledge Base

Add or modify enterprise knowledge records in `knowledge.json`.

Example:

```json
[
  {
    "text": "Employees receive 24 days of paid leave per year.",
    "category": "leave",
    "is_active": true
  },
  {
    "text": "Employees receive Rs 3000 per month for gym reimbursement.",
    "category": "reimbursement",
    "is_active": true
  }
]
```

### Step 6: Run the Application

```bash
python main.py
```

The application will generate embeddings, upload the knowledge records to Qdrant, retrieve relevant information, and generate answers through the Groq API.

## 8. Key Concepts Demonstrated

| Concept | Implementation |
|---|---|
| Retrieval-Augmented Generation | Retrieve knowledge before LLM generation |
| Text Embeddings | Sentence Transformers |
| Vector Database | Qdrant Cloud |
| Semantic Search | Cosine similarity |
| Metadata Filtering | Qdrant payload filters |
| Vector Storage | Qdrant points |
| Prompt Engineering | Context-based LLM instructions |
| LLM Integration | Groq API |
| Environment Management | python-dotenv |

## 9. Current Limitations

- Uses a predefined JSON knowledge base.
- No PDF or DOCX ingestion pipeline.
- No document chunking implementation.
- No frontend or REST API.
- No conversation memory.
- No source citation functionality.
- No reranking mechanism.
- Knowledge records are re-embedded and upserted whenever the application runs.
- LLM-generated responses may still contain inaccuracies.

## 10. Future Improvements

- Support PDF and DOCX document ingestion.
- Implement document chunking for larger knowledge bases.
- Add incremental document ingestion.
- Introduce retrieval score thresholds.
- Implement reranking for improved retrieval quality.
- Add source references to generated answers.
- Build a frontend using Streamlit or a REST API using FastAPI.
- Add conversation history for multi-turn interactions.
- Introduce logging, monitoring, and error handling.

## 11. Interview Explanation

**Short Explanation:**

I developed an Enterprise Knowledge Assistant using Retrieval-Augmented Generation. It uses Sentence Transformers to convert enterprise knowledge documents into embeddings, stores them in Qdrant Cloud, and retrieves relevant information through semantic search and metadata filtering. The retrieved context is then passed to an LLM through the Groq API to generate answers grounded in the available knowledge base.

**Key Technical Decision:**

I separated the retrieval and generation stages. Qdrant handles semantic retrieval, while the LLM handles natural-language answer generation. This allows the application to use external knowledge without requiring the LLM to memorize the enterprise information.

---

**Note:** This is an experimental RAG implementation. Generated answers should be verified against the original enterprise documents before being used for important decisions.
