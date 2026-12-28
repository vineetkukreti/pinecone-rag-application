# 📎 RAG Chatbot Application — Project Summary

## ✅ What Has Been Built

A **production-grade RAG (Retrieval-Augmented Generation) chatbot** that allows users to upload documents and chat with their content using AI-powered semantic search.

---

## 🎯 Key Features Implemented

### 1. **Multi-Format Document Support**
- ✅ **PDF** — Page-by-page text extraction with page markers
- ✅ **TXT** — Multi-encoding support (UTF-8, Latin-1, CP1252)
- ✅ **DOCX** — Paragraph extraction with heading hierarchy preservation
- ✅ **XLSX** — Smart tabular data conversion to natural language
- ✅ **CSV** — Delimiter detection + structured text conversion

### 2. **Intelligent Text Processing**
- ✅ **Recursive text chunking** — Preserves semantic boundaries (paragraphs → sentences → words)
- ✅ **Configurable chunk size** (1000 chars) and overlap (200 chars)
- ✅ **Special handling for tabular data** — Converts rows to "Column: Value | Column: Value" format for meaningful embeddings

### 3. **Vector Search & Embeddings**
- ✅ **OpenAI text-embedding-3-small** — 1536-dimensional embeddings
- ✅ **Pinecone vector database** — Serverless index with cosine similarity
- ✅ **Batch processing** — Efficient embedding generation for multiple chunks
- ✅ **Metadata storage** — Document name, chunk index, and full text stored with vectors

### 4. **RAG Chat Pipeline**
- ✅ **Query embedding** → **Vector search** → **Context assembly** → **GPT response**
- ✅ **GPT-4o-mini** for cost-effective, fast responses
- ✅ **Source references** — Shows which documents contributed to each answer
- ✅ **Relevance scoring** — Displays match percentage for transparency

### 5. **Document Management**
- ✅ **Upload** — Drag & drop or click to browse
- ✅ **List** — View all uploaded documents with metadata
- ✅ **Delete** — Cascading deletion (removes from both SQLite and Pinecone)
- ✅ **Status tracking** — Processing → Ready → Error states

### 6. **Modern UI/UX**
- ✅ **Dark mode with glassmorphism** — Premium, modern aesthetic
- ✅ **Responsive layout** — Works on desktop and mobile
- ✅ **Real-time progress** — Upload progress bar with status updates
- ✅ **Typing indicators** — Shows when AI is thinking
- ✅ **Toast notifications** — Success/error feedback
- ✅ **Source citations** — Expandable source references in chat

### 7. **Production-Ready Architecture**
- ✅ **Clean code structure** — Separation of concerns (routers, services, models)
- ✅ **Type safety** — Pydantic schemas + SQLAlchemy typed models
- ✅ **Error handling** — Comprehensive try-catch with user-friendly messages
- ✅ **Logging** — Structured logging throughout the application
- ✅ **Health checks** — Endpoint to monitor Pinecone connection and stats
- ✅ **Database migrations** — Auto-create tables on startup

---

## 📂 Project Structure

```
pinecone-rag-application/
├── .env                          # API keys (configured)
├── .gitignore                    # Git ignore rules
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── start.sh                      # Startup script ⭐
├── main.py                       # FastAPI entry point
│
├── .agent/plan/
│   └── IMPLEMENTATION_PLAN.md    # Detailed architecture & design docs
│
├── app/
│   ├── config.py                 # Settings & environment loading
│   ├── database.py               # SQLite + SQLAlchemy setup
│   │
│   ├── models/
│   │   └── document.py           # Document & Chunk ORM models
│   │
│   ├── schemas/
│   │   └── document.py           # Pydantic request/response schemas
│   │
│   ├── routers/
│   │   ├── documents.py          # Upload, list, delete endpoints
│   │   └── chat.py               # RAG query endpoint
│   │
│   ├── services/
│   │   ├── file_parser.py        # Multi-format text extraction ⭐
│   │   ├── text_chunker.py       # Recursive text splitting ⭐
│   │   ├── embedding_service.py  # OpenAI embeddings
│   │   ├── pinecone_service.py   # Vector operations
│   │   └── chat_service.py       # RAG pipeline orchestration ⭐
│   │
│   └── utils/
│       └── helpers.py            # Shared utilities
│
├── static/                       # Frontend
│   ├── index.html                # Main HTML
│   ├── css/styles.css            # Complete design system ⭐
│   └── js/app.js                 # Frontend logic ⭐
│
├── data/                         # SQLite database (auto-created)
└── uploads/                      # Temporary file storage
```

---

## 🚀 How to Run

### **Quick Start (Recommended)**
```bash
./start.sh
```

This script will:
1. ✅ Check/create virtual environment
2. ✅ Install dependencies if needed
3. ✅ Validate `.env` file
4. ✅ Start the server on http://localhost:8000

### **Manual Start**
```bash
# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Start server
uvicorn main:app --reload --port 8000
```

---

## 🔧 Configuration

Your `.env` file is already configured with:
```env
OPENAI_API_KEY=sk-proj-...
PINECONE_API_KEY=pcsk_...
INDEX_NAME=dev-rag-index
```

**Customizable settings in `app/config.py`:**
- Embedding model (default: `text-embedding-3-small`)
- Chat model (default: `gpt-4o-mini`)
- Chunk size (default: 1000 chars)
- Chunk overlap (default: 200 chars)
- Top-K results (default: 5)

---

## 📊 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/documents/upload` | Upload a document (PDF, TXT, DOCX, XLSX, CSV) |
| `GET` | `/api/documents` | List all uploaded documents |
| `GET` | `/api/documents/{id}` | Get document details |
| `DELETE` | `/api/documents/{id}` | Delete document + all vectors |
| `POST` | `/api/chat/query` | Ask a question against documents |
| `GET` | `/api/health` | Health check (Pinecone status, stats) |

**Interactive API docs:** http://localhost:8000/docs

---

## 🎨 Design Highlights

### **Frontend**
- **Dark mode** with vibrant purple accent (`#6c63ff`)
- **Glassmorphism** effects with backdrop blur
- **Smooth animations** — Fade-ins, slide-ins, typing indicators
- **Responsive** — Mobile-friendly layout
- **Accessibility** — Semantic HTML, ARIA labels

### **Backend**
- **Clean architecture** — Routers → Services → Data Access
- **Type safety** — Pydantic + SQLAlchemy typed models
- **Error handling** — User-friendly error messages
- **Logging** — Structured logs for debugging
- **Same-origin by default** — Cross-origin browser access is disabled unless `CORS_ALLOWED_ORIGINS` is explicitly set (no wildcards or credentials)

---

## 🧠 How RAG Works in This Application

1. **Upload** → User uploads a document (e.g., PDF)
2. **Parse** → Extract text using format-specific parser
3. **Chunk** → Split text into 1000-char chunks with 200-char overlap
4. **Embed** → Generate 1536-dim vectors for each chunk (OpenAI)
5. **Store** → Upsert vectors to Pinecone with metadata
6. **Query** → User asks a question
7. **Search** → Convert question to vector, find top-5 similar chunks
8. **Generate** → GPT-4o-mini generates answer using retrieved context
9. **Respond** → Return answer with source references

---

## 🔍 Special Features

### **1. Smart Tabular Data Handling**
CSV and XLSX files are converted to natural language:
```
Original CSV:
Name, Age, City
Alice, 30, NYC

Converted to:
Row 1: Name: Alice | Age: 30 | City: NYC
```

This ensures each chunk retains column context for meaningful embeddings.

### **2. Cascading Deletion**
When you delete a document:
- ✅ Removes from SQLite (document + chunks)
- ✅ Removes from Pinecone (all vectors with matching `document_id`)
- ✅ Ensures deleted content won't appear in future searches

### **3. Source References**
Every AI response includes:
- Document name
- Chunk index
- Relevance score (0-100%)
- Text preview (first 200 chars)

---

## 📈 Next Steps / Potential Enhancements

### **Backend**
- [ ] Add user authentication (JWT tokens)
- [ ] Support for larger files (streaming upload)
- [ ] Background task queue (Celery) for processing
- [ ] PostgreSQL instead of SQLite for production
- [ ] Rate limiting on API endpoints
- [ ] Document versioning (re-upload same file)

### **Frontend**
- [ ] Chat history persistence
- [ ] Export chat as PDF/Markdown
- [ ] Folder organization for documents
- [ ] Advanced search filters (by file type, date)
- [ ] Dark/light mode toggle
- [ ] Multi-language support

### **AI/ML**
- [ ] Hybrid search (keyword + semantic)
- [ ] Re-ranking with cross-encoder
- [ ] Fine-tuned embeddings for domain-specific content
- [ ] Streaming responses (SSE)
- [x] Follow-up questions (rewritten to stand alone; history is sent by the client)

---

## 🎓 Learning Outcomes

This project demonstrates:
- ✅ **RAG architecture** — End-to-end implementation
- ✅ **Vector databases** — Pinecone setup, indexing, querying
- ✅ **OpenAI API** — Embeddings + chat completions
- ✅ **FastAPI** — Modern Python web framework
- ✅ **SQLAlchemy** — ORM with typed models
- ✅ **Clean code** — Separation of concerns, type safety
- ✅ **Production patterns** — Error handling, logging, health checks
- ✅ **Frontend integration** — Vanilla JS with modern UX

---

## 📝 License

MIT

---

**Built with ❤️ using FastAPI, Pinecone, and OpenAI**
