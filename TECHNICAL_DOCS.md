# RAG Chatbot — Technical Documentation

## System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────────┐
│                           USER INTERFACE                                │
│  ┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────┐  │
│  │  Document Panel  │  │   Chat Panel     │  │   Status Bar         │  │
│  │  - Upload        │  │   - Messages     │  │   - Connection       │  │
│  │  - List          │  │   - Input        │  │   - Stats            │  │
│  │  - Delete        │  │   - Sources      │  │                      │  │
│  └────────┬─────────┘  └────────┬─────────┘  └──────────────────────┘  │
└───────────┼─────────────────────┼─────────────────────────────────────┘
            │                     │
            │ REST API            │ REST API
            ▼                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          FASTAPI BACKEND                                │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │                        ROUTERS LAYER                             │  │
│  │  ┌──────────────────┐              ┌──────────────────┐          │  │
│  │  │ documents.py     │              │ chat.py          │          │  │
│  │  │ - POST /upload   │              │ - POST /query    │          │  │
│  │  │ - GET /list      │              │                  │          │  │
│  │  │ - DELETE /{id}   │              │                  │          │  │
│  │  └────────┬─────────┘              └────────┬─────────┘          │  │
│  └───────────┼──────────────────────────────────┼────────────────────┘  │
│              │                                  │                       │
│  ┌───────────┼──────────────────────────────────┼────────────────────┐  │
│  │           │         SERVICES LAYER           │                    │  │
│  │           ▼                                  ▼                    │  │
│  │  ┌─────────────────┐                ┌─────────────────┐          │  │
│  │  │ Document Upload │                │ Chat Service    │          │  │
│  │  │ Pipeline        │                │ (RAG)           │          │  │
│  │  │                 │                │                 │          │  │
│  │  │ 1. file_parser  │                │ 1. Query embed  │          │  │
│  │  │    ├─ PDF       │                │ 2. Vector search│          │  │
│  │  │    ├─ DOCX      │                │ 3. Context build│          │  │
│  │  │    ├─ XLSX/CSV  │                │ 4. GPT generate 
│          │  │
│  │  │    └─ TXT       │                │                 │          │  │
│  │  │                 │                │                 │          │  │
│  │  │ 2. text_chunker │                │                 │          │  │
│  │  │    - Recursive  │                │                 │          │  │
│  │  │    - Overlap    │                │                 │          │  │
│  │  │                 │                │                 │          │  │
│  │  │ 3. embedding    │                │                 │          │  │
│  │  │    - Batch API  │                │                 │          │  │
│  │  │                 │                │                 │          │  │
│  │  │ 4. pinecone     │                │                 │          │  │
│  │  │    - Upsert     │                │                 │          │  │
│  │  │                 │                │                 │          │  │
│  │  │ 5. database     │                │                 │          │  │
│  │  │    - Save meta  │                │                 │          │  │
│  │  └────────┬────────┘                └────────┬────────┘          │  │
│  └───────────┼──────────────────────────────────┼────────────────────┘  │
│              │                                  │                       │
│  ┌───────────┼──────────────────────────────────┼────────────────────┐  │
│  │           │      DATA ACCESS LAYER           │                    │  │
│  │           ▼                                  ▼                    │  │
│  │  ┌─────────────────┐              ┌─────────────────┐            │  │
│  │  │ SQLite          │              │ Pinecone        │            │  │
│  │  │ ┌─────────────┐ │              │ ┌─────────────┐ │            │  │
│  │  │ │ documents   │ │              │ │ vectors     │ │            │  │
│  │  │ │ - id        │ │              │ │ - id        │ │            │  │
│  │  │ │ - filename  │ │              │ │ - values[]  │ │            │  │
│  │  │ │ - status    │ │              │ │ - metadata  │ │            │  │
│  │  │ └─────────────┘ │              │ │   - doc_id  │ │            │  │
│  │  │ ┌─────────────┐ │              │ │   - text    │ │            │  │
│  │  │ │ chunks      │ │              │ │   - index   │ │            │  │
│  │  │ │ - id        │ │              │ └─────────────┘ │            │  │
│  │  │ │ - doc_id    │ │              │                 │            │  │
│  │  │ │ - text      │ │              │ Cosine Search   │            │  │
│  │  │ │ - vector_id │ │              │ 1536 dims       │            │  │
│  │  │ └─────────────┘ │              │                 │            │  │
│  │  └─────────────────┘              └─────────────────┘            │  │
│  └─────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────────┐
                    │   EXTERNAL SERVICES         │
                    │  ┌────────────────────────┐ │
                    │  │ OpenAI API             │ │
                    │  │ - text-embedding-3-sm  │ │
                    │  │ - gpt-4o-mini          │ │
                    │  └────────────────────────┘ │
                    └─────────────────────────────┘
```

---

## Data Flow: Document Upload

```
1. User selects file (PDF, DOCX, XLSX, CSV, TXT)
   │
   ▼
2. Frontend: FormData upload → POST /api/documents/upload
   │
   ▼
3. Backend: Save file temporarily to disk
   │
   ▼
4. file_parser.py: Extract text based on file type
   │
   ├─ PDF    → PyPDF2 (page-by-page extraction)
   ├─ DOCX   → python-docx (paragraphs + tables)
   ├─ XLSX   → openpyxl + pandas (convert to NL)
   ├─ CSV    → pandas (convert to NL)
   └─ TXT    → direct read (multi-encoding)
   │
   ▼
5. text_chunker.py: Recursive split
   │
   ├─ Try split on "\n\n" (paragraphs)
   ├─ Try split on "\n" (lines)
   ├─ Try split on ". " (sentences)
   ├─ Try split on " " (words)
   └─ Hard split if needed
   │
   ├─ Apply 200-char overlap between chunks
   └─ Result: List of TextChunk objects
   │
   ▼
6. embedding_service.py: Generate embeddings
   │
   ├─ Batch chunks (up to 2048 inputs and 300,000 UTF-8 bytes per API call)
   ├─ Call OpenAI embeddings API
   └─ Result: List of 1536-dim vectors
   │
   ▼
7. pinecone_service.py: Upsert vectors
   │
   ├─ Prepare vector records with metadata:
   │  {
   │    id: chunk_uuid,
   │    values: [1536 floats],
   │    metadata: {
   │      document_id: doc_uuid,
   │      document_name: filename,
   │      chunk_index: 0,
   │      chunk_text: "...",
   │      file_type: "pdf"
   │    }
   │  }
   │
   ├─ Batch upsert (100 vectors per call)
   └─ Result: Vectors stored in Pinecone
   │
   ▼
8. database.py: Save metadata to SQLite
   │
   ├─ Insert Document record (id, filename, status=ready)
   └─ Insert Chunk records (id, doc_id, text, vector_id)
   │
   ▼
9. Response: Return document details to frontend
   │
   ▼
10. Frontend: Update document list, show success notification
```

---

## Data Flow: Chat Query

```
1. User types question: "What are the key findings?"
   │
   ▼
2. Frontend: POST /api/chat/query { question: "...", history: [...] }
   │
   ▼
   question_rewriter.py: only if history is not empty
   │
   ├─ Ask GPT-4o-mini for a version that stands alone
   ├─ Use it in place of the question in every step below
   └─ On failure: keep the question as typed
   │
   ▼
3. embedding_service.py: Generate query embedding
   │
   ├─ Call OpenAI embeddings API
   └─ Result: 1536-dim query vector
   │
   ▼
4. pinecone_service.py: Vector similarity search
   │
   ├─ Query Pinecone with query vector
   ├─ Use cosine similarity metric
   ├─ Return top-5 matches
   └─ Result: List of matching chunks with scores
   │
   ▼
5. answer_prompt.py: Build the prompt
   │
   ├─ Extract chunk_text from each match
   ├─ Make a random code for this request
   └─ Wrap each chunk: <passage-CODE document="filename" chunk=N>text</passage-CODE>
   │
   ▼
6. chat_service.py: Generate answer
   │
   ├─ Build prompt:
   │  System: "You are a document assistant..."
   │  User: "Context: {passages}\n\nQuestion: {question}"
   │
   ├─ Call OpenAI chat completions API (GPT-4o-mini)
   ├─ List file names in the answer that are not among the sources
   └─ Result: Generated answer text
   │
   ▼
7. Response: Return answer + source references
   {
     answer: "Based on the documents...",
     sources: [
       {
         document_name: "report.pdf",
         chunk_index: 3,
         relevance_score: 0.89,
         text_preview: "The key findings are..."
       }
     ]
   }
   │
   ▼
8. Frontend: Display answer with expandable sources
```

---

## Data Flow: Document Deletion

```
1. User clicks delete button on document card
   │
   ▼
2. Frontend: Show confirmation modal
   │
   ▼
3. User confirms deletion
   │
   ▼
4. Frontend: DELETE /api/documents/{doc_id}
   │
   ▼
5. Backend: Fetch document from SQLite
   │
   ▼
6. pinecone_service.py: Delete vectors
   │
   ├─ Use metadata filter: { document_id: {$eq: doc_id} }
   └─ Pinecone deletes all matching vectors
   │
   ▼
7. database.py: Delete document record
   │
   ├─ SQLAlchemy cascade delete
   └─ Automatically deletes associated chunks
   │
   ▼
8. Response: Confirm deletion
   │
   ▼
9. Frontend: Remove from document list, show success notification
```

---

## File Type Handling Details

### PDF
```python
# PyPDF2 extracts text page by page
for page_num, page in enumerate(pdf.pages):
    text = page.extract_text()
    result += f"[Page {page_num + 1}]\n{text}\n\n"
```

### DOCX
```python
# python-docx extracts paragraphs and tables
for paragraph in doc.paragraphs:
    if paragraph.style.name.startswith("Heading"):
        result += f"## {paragraph.text}\n"
    else:
        result += f"{paragraph.text}\n"

for table in doc.tables:
    # Extract table as structured text
```

### XLSX / CSV
```python
# Convert tabular data to natural language
# Original:
#   Name    Age   City
#   Alice   30    NYC
#   Bob     25    LA

# Converted:
# Row 1: Name: Alice | Age: 30 | City: NYC
# Row 2: Name: Bob | Age: 25 | City: LA

# This preserves column context in each chunk!
```

---

## Chunking Strategy

### Recursive Character Splitter
```python
def chunk_text(text, chunk_size=1000, chunk_overlap=200):
    # 1. Try to split on paragraph boundaries ("\n\n")
    # 2. If pieces too large, split on line boundaries ("\n")
    # 3. If still too large, split on sentence boundaries (". ")
    # 4. If still too large, split on clause boundaries (", ")
    # 5. If still too large, split on word boundaries (" ")
    # 6. Last resort: hard split by character count
    
    # Each piece adds at most chunk_size - chunk_overlap new characters, so
    # chunks stay within chunk_size once overlap is added
    # Find clean word boundaries for overlap start
```

**Why this matters:**
- ✅ Preserves semantic meaning
- ✅ Avoids splitting mid-sentence
- ✅ Overlap ensures context isn't lost at boundaries
- ✅ Better embedding quality → Better search results

---

## Database Schema

### SQLite Tables

```sql
-- Documents: Tracks uploaded files
CREATE TABLE documents (
    id          TEXT PRIMARY KEY,      -- UUID
    filename    TEXT NOT NULL,
    file_type   TEXT NOT NULL,         -- pdf, txt, docx, xlsx, csv
    file_size   INTEGER NOT NULL,
    chunk_count INTEGER DEFAULT 0,
    status      TEXT DEFAULT 'processing',  -- processing, ready, error
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    updated_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);

-- Chunks: Individual text pieces with vector IDs
CREATE TABLE chunks (
    id          TEXT PRIMARY KEY,      -- UUID
    document_id TEXT NOT NULL,         -- Foreign key
    chunk_index INTEGER NOT NULL,
    text        TEXT NOT NULL,
    char_count  INTEGER NOT NULL,
    vector_id   TEXT NOT NULL,         -- Links to Pinecone
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);
```

### Pinecone Index

```
Index: dev-rag-index
Dimension: 1536
Metric: cosine
Spec: Serverless (AWS us-east-1)

Vector structure:
{
  id: "chunk-uuid",
  values: [1536 floats],
  metadata: {
    document_id: "doc-uuid",
    document_name: "report.pdf",
    chunk_index: 0,
    chunk_text: "Full text of the chunk...",
    file_type: "pdf"
  }
}
```

---

## Configuration

### Environment Variables (.env)
```env
OPENAI_API_KEY=sk-proj-...
PINECONE_API_KEY=pcsk_...
INDEX_NAME=dev-rag-index
```

### Application Settings (app/config.py)
```python
embedding_model = "text-embedding-3-small"  # 1536 dims
embedding_dimensions = 1536
chat_model = "gpt-4o-mini"                  # Fast, cost-effective
chat_temperature = 0.3                       # Low = more focused
chat_max_tokens = 1024

chunk_size = 1000                            # Max characters per chunk, overlap included
chunk_overlap = 200                          # Overlap for context

top_k_results = 5                            # Chunks to retrieve
```

---

## API Response Examples

### Upload Document
```json
POST /api/documents/upload

Response:
{
  "message": "Document 'report.pdf' uploaded and processed successfully.",
  "document": {
    "id": "123e4567-e89b-12d3-a456-426614174000",
    "filename": "report.pdf",
    "file_type": "pdf",
    "file_size": 524288,
    "chunk_count": 15,
    "status": "ready",
    "created_at": "2026-02-11T12:00:00Z"
  }
}
```

### Chat Query
```json
POST /api/chat/query
{
  "question": "What are the key findings?",
  "history": []
}

Response:
{
  "answer": "Based on the uploaded documents, the key findings are:\n\n1. Revenue increased by 25%\n2. Customer satisfaction improved to 92%\n3. Market share grew by 5 percentage points",
  "sources": [
    {
      "document_name": "report.pdf",
      "chunk_index": 3,
      "relevance_score": 0.8934,
      "text_preview": "The quarterly results show significant growth..."
    }
  ],
  "tokens_used": 456,
  "rewritten_question": null,
  "unlisted_files": []
}
```

---

## Performance Considerations

### Embedding Generation
- **Batch size:** Up to 2048 texts and 300,000 UTF-8 bytes per API call. OpenAI's limit is 300,000 tokens; a token is at least one byte, so the byte count can never underestimate it
- **Cost:** ~$0.00002 per 1K tokens (text-embedding-3-small)
- **Speed:** ~1-2 seconds for 50 chunks

### Vector Search
- **Latency:** <100ms for top-5 results
- **Scalability:** Pinecone serverless auto-scales
- **Cost:** Free tier: 100K vectors, 5M queries/month

### Chat Completion
- **Model:** GPT-4o-mini
- **Cost:** ~$0.15 per 1M input tokens, ~$0.60 per 1M output tokens
- **Speed:** ~1-3 seconds per response

---

## Security Notes

⚠️ **Current Implementation (POC):**
- No authentication/authorization
- Cross-origin browser access is disabled by default (`CORS_ALLOWED_ORIGINS` is empty) because the UI is served from the same origin. When origins are listed, wildcards (`*`), `null`, and credentials (`Access-Control-Allow-Credentials`) are still disallowed. Note that CORS only protects browser cross-origin reads and preflighted requests (such as `DELETE` and JSON `POST`); browsers can still submit simple `multipart/form-data` uploads without preflight (without reading the response), and direct non-browser requests remain unauthenticated
- API keys in `.env` (not committed to git)
- No rate limiting
- No input sanitization beyond file type validation. File names are stored exactly as sent, so any client must treat them as untrusted text
- The web page sets file names as text, never as HTML, and a Content Security Policy in `static/index.html` blocks inline scripts and `on*` handlers. Attach new event handlers in `app.js`, or the browser will ignore them

🔒 **Production Recommendations:**
- Add JWT authentication
- Implement rate limiting (per user/IP)
- Add input validation/sanitization
- Use secrets manager for API keys
- Enable HTTPS
- Pair any `CORS_ALLOWED_ORIGINS` entries with authentication
- Implement user quotas
