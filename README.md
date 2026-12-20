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

## 📊 Evaluation

An offline evaluation harness lives in `rag_eval/`. It makes no API calls, so it runs in CI without keys. It chunks a small synthetic corpus (8 fictional cloud-provider docs, 20 labelled queries in `rag_eval/data/`) with the app's real `chunk_text`, then scores:

- **Retrieval:** recall@k, precision@k, MRR and nDCG@k at document level.
- **Generation:** faithfulness, answer relevancy and token F1 against a reference answer.
- **No-context ablation:** an abstaining "model" that sees no context.

```bash
python -m rag_eval.harness                    # print the results table
python -m rag_eval.harness --min-recall 0.85  # exit 1 if recall@k regresses
python -m pytest -q                           # unit tests
```

Results (k=3, chunk_size=200, overlap=40; deterministic extractive generator):

| config | recall@3 | precision@3 | mrr | ndcg@3 | faithfulness | answer_relevancy | answer_f1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bm25 | 0.950 | 0.350 | 0.917 | 0.925 | 1.000 | 0.490 | 0.650 |
| tfidf | 0.950 | 0.350 | 0.917 | 0.925 | 1.000 | 0.490 | 0.650 |
| hybrid_rrf | 0.950 | 0.350 | 0.917 | 0.925 | 1.000 | 0.490 | 0.650 |
| no_context_ablation | 0.950 | 0.350 | 0.917 | 0.925 | 1.000 | 0.025 | 0.000 |

How to read this table:
- **Faithfulness on its own is misleading.** The no-context ablation scores a perfect 1.0 because an abstention makes no claims. Only relevancy and F1 show that it answers nothing. Always report the three metrics together. (The ablation row repeats hybrid retrieval scores; its generator just ignores them.)
- **The dataset is small and easy.** On this corpus the three lexical retrievers perform identically. The table checks that the harness works and catches regressions. It is not a benchmark of the production Pinecone + Cohere stack.
- **The generation metrics are lexical proxies** for RAGAS-style metrics (Es et al., 2023). They are deterministic and cheap, but they do not replace an LLM judge or human review.
- **To evaluate the live pipeline**, write an adapter that implements `retrieve(query, k) -> list[chunk_id]` around `query_vectors` and `rerank`, and pass it to `rag_eval.harness.evaluate`. The adapter needs your own API keys.

---

## ⚙️ Configuration

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required. Embeddings and chat completions. |
| `PINECONE_API_KEY` | Required. Pinecone vector index. |
| `INDEX_NAME` | Pinecone index name (default `dev-rag-index`). |
| `COHERE_API_KEY` | Cohere reranker (`rerank-english-v3.0`). |

See also `TECHNICAL_DOCS.md` and `docs/reranking-explainer.md`.
