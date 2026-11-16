# 📎 Pinecone RAG Chatbot

A production-grade **Retrieval-Augmented Generation (RAG)** chatbot built with **FastAPI**, **Pinecone**, and **OpenAI**. Upload documents in multiple formats and chat with their content using AI-powered semantic search.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green.svg)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector_DB-purple.svg)
![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o--mini-orange.svg)

---

## ✨ Features

- **Multi-format document upload**: PDF, TXT, DOCX, XLSX, CSV
- **Intelligent text chunking**: Recursive character splitting with semantic boundary preservation
- **Smart tabular data handling**: CSV/XLSX rows converted to natural language for meaningful embeddings
- **Semantic search**: Pinecone vector similarity search with cosine distance
- **Reranking**: Cohere reranker (`rerank-english-v3.0`) re-orders retrieved chunks
- **AI-powered responses**: GPT-4o-mini generates answers with source references
- **Document management**: Upload, view, and delete documents (cascading to vector DB)
- **Modern dark UI**: Glassmorphism design with animations and responsive layout
- **Health monitoring**: Real-time Pinecone connection status and stats

---

## 🏗️ Architecture

```
Frontend (HTML/CSS/JS) → FastAPI Backend → Services Layer
                                            ├── File Parser (multi-format)
                                            ├── Text Chunker (recursive split)
                                            ├── Embedding Service (OpenAI)
                                            ├── Pinecone Service (vector ops)
                                            └── Chat Service (RAG pipeline)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- OpenAI API key
- Pinecone API key
- **uv** (recommended) or pip

### 1. Setup

```bash
cd pinecone-rag-application
```

Copy `.env.example` to `.env` and fill in your keys (see Configuration below).

### 2. Install uv (if not installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 3. Run the Application

**Option 1: Startup script (uses `uv sync`)**
```bash
./start.sh
```

**Option 2: Manual setup with uv**
```bash
# Create venv and install dependencies
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Start server
uvicorn main:app --reload --port 8000
```

**Option 3: Traditional pip (slower)**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

**Note:** The frontend and backend run on the **same port (8000)** — FastAPI serves both the API endpoints and the static HTML/CSS/JS files.

**Why uv?** It's 10-100x faster than pip for installing packages!

---

## 📁 Project Structure

```
├── main.py                       # FastAPI entry point
├── app/
│   ├── config.py                 # Settings & env loading
│   ├── database.py               # SQLite + SQLAlchemy setup
│   ├── models/document.py        # ORM models (Document, Chunk)
│   ├── schemas/document.py       # Pydantic request/response schemas
│   ├── routers/
│   │   ├── documents.py          # Upload, list, delete endpoints
│   │   └── chat.py               # RAG query endpoint
│   ├── services/
│   │   ├── file_parser.py        # Multi-format text extraction
│   │   ├── text_chunker.py       # Recursive text splitting
│   │   ├── embedding_service.py  # OpenAI embedding generation
│   │   ├── pinecone_service.py   # Pinecone vector operations
│   │   ├── reranker_service.py   # Cohere reranking
│   │   └── chat_service.py       # RAG pipeline orchestration
│   └── utils/helpers.py          # Shared utilities
├── static/                       # Frontend (HTML/CSS/JS)
├── data/                         # SQLite database
└── uploads/                      # Temporary file storage
```

---

## 🔗 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/documents/upload` | Upload a document |
| `GET` | `/api/documents` | List all documents |
| `GET` | `/api/documents/{id}` | Get document details |
| `DELETE` | `/api/documents/{id}` | Delete document + vectors |
| `POST` | `/api/chat/query` | Ask a question |
| `GET` | `/api/health` | Health check |

Interactive API docs available at [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 🧠 How RAG Works

1. **Upload** → File is parsed, text is extracted
2. **Chunk** → Text is split into overlapping semantic chunks
3. **Embed** → Each chunk is converted to a 1536-dim vector via OpenAI
4. **Store** → Vectors are stored in Pinecone with metadata
5. **Query** → User question is embedded and matched against stored vectors
6. **Generate** → Top matching chunks form context for GPT to generate an answer

---

## ⚙️ Configuration

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required. Embeddings and chat completions. |
| `PINECONE_API_KEY` | Required. Pinecone vector index. |
| `INDEX_NAME` | Pinecone index name (default `dev-rag-index`). |
| `COHERE_API_KEY` | Cohere reranker (`rerank-english-v3.0`). |

See also `TECHNICAL_DOCS.md` and `docs/reranking-explainer.md`.
