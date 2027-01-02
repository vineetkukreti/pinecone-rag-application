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
- **Reranking**: Cohere reranker (`rerank-english-v3.0`) re-orders retrieved chunks; optional, falls back to vector-search order
- **AI-powered responses**: GPT-4o-mini generates answers with source references
- **Follow-up questions**: "And how long does it last?" is rewritten into a question that stands alone before searching, and the page shows the rewrite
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
│   │   ├── chunk_context.py      # File name and section path context for search
│   │   ├── embedding_service.py  # OpenAI embedding generation
│   │   ├── pinecone_service.py   # Pinecone vector operations
│   │   ├── index_health.py       # No-answer diagnosis and DB/Pinecone health check
│   │   ├── reranker_service.py   # Cohere reranking
│   │   ├── question_rewriter.py  # Makes follow-up questions stand alone
│   │   ├── answer_prompt.py      # Passage layout and file name check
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
| `POST` | `/api/chat/stream` | Ask a question, answer streamed as Server-Sent Events |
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

### Follow-up questions

The server keeps no conversation state. The client sends earlier turns with each question, oldest first:

```json
{
  "question": "And how long does it last?",
  "history": [{"question": "What does Plan B cost?", "answer": "Plan B costs 40 euros."}]
}
```

- **With history**, one extra GPT-4o-mini call rewrites the question using the last 3 turns. The rewrite is what gets embedded, searched, reranked and answered.
- **Without history**, that call is skipped, so a first question costs the same as before.
- **You can see the rewrite.** `/query` returns it as `rewritten_question` and `/stream` sends a `rewrite` event first. The page shows it as "Searched for: …", so a wrong guess is visible. If the question came back unchanged, nothing is shown.
- **Earlier answers are not evidence.** They help to understand the question, but the answering model only gets the retrieved chunks.

`history` is optional, so existing clients keep working. The page forgets the conversation when it is reloaded.

### One document cannot pass for another

Uploaded text is untrusted. Passages used to be labelled with a plain line, `[Source: name, Chunk 1]`, and separated by `---`. A file called `notes.txt` could contain those characters itself, and the prompt was then identical to one with a real second file. No model could have told them apart.

Now each passage sits between tags that hold a random code made for that request:

```
<passage-3f9c0a5be1d27846 document="notes.txt" chunk=1>
...text, exactly as it was parsed...
</passage-3f9c0a5be1d27846>
```

- **A document cannot forge the tag**, because it was written before the code existed. A tag copied from an earlier prompt has the wrong code. File names are quoted as JSON strings, so a name cannot break out either.
- **File names in the answer are checked.** If the answer names a file that is not one of its sources, `/query` lists it in `unlisted_files`, `/stream` sends an `unlisted_files` event, and the page shows a warning.
- **Why not JSON passages?** They are just as hard to forge, but OpenAI's [GPT-4.1 prompting guide](https://developers.openai.com/cookbook/examples/gpt4-1_prompting_guide) reports that JSON "performed particularly poorly" for many documents and that XML did well. That guide covers another model and longer contexts.

Limits:
- The tests show that the layout is unambiguous. They do not show how GPT-4o-mini behaves: no paid calls were made, so the effect on answers is unmeasured.
- This does not stop prompt injection. The prompt says not to follow instructions inside passages, but a model may still do so.
- A document may honestly mention another file, so the warning means "check this", not "this is wrong". Only names ending in an uploadable file type are checked. The end of a source's name counts as that source ("notes.pdf" for "Priya's notes.pdf").
- With three passages, the prompt is about 700 characters longer per question.

### Chunking guarantees

`app/services/text_chunker.py` defaults to 1,000-character chunks with up to 200 characters of overlap. `tests/test_text_chunker.py` checks these properties on seeded random text:

- No chunk is longer than `chunk_size`, overlap included.
- Every chunk is an exact slice of the parsed text, so punctuation and line breaks survive at boundaries.
- Nothing but whitespace is dropped between chunks.
- `chunk_overlap=0` means no overlap. An overlap that is negative or not smaller than `chunk_size` raises `ValueError`.

Earlier versions broke the first, second and fourth. On a synthetic 20,000-word text at the default settings, 133 of 142 chunks were over the limit (longest 1,199 characters). The same text now gives 178 chunks (longest 998), so expect more vectors per document. Documents already indexed keep their old chunks until you delete and re-upload them.

### Document and section context for search

A chunk taken from the middle of a file often drops who or what it is about: `"The standard notice period is 5 weeks."` says nothing about which company's handbook it came from, or which section it sat under.

`app/services/chunk_context.py` adds a short header to the text sent for embedding (on upload) and to the text sent to Cohere reranking (at query time):

```
Document: driftstone_handbook.pdf
Section: Employee Handbook > Termination and Notice

The standard notice period is 5 weeks...
```

- **Original passages stay untouched.** Pinecone's `chunk_text`, SQLite's `chunks.text`, the source previews in the UI, and the passages shown to GPT keep the raw parsed chunk text without this header.
- **Full section path.** `Section:` lists the headings above the chunk, outermost first, so "Refunds" under "Germany" and "Refunds" under "France" get different labels. Paths over 120 characters lose whole headings from the left. If a chunk already begins with its own heading line, only the parent headings are listed.
- **What counts as a heading.** Markdown/DOCX `#` headings, underlined Setext headings, and XLSX sheet headers (`[Sheet Name]` above `Columns: ...`). `[Page N]`, `[Table N]`, and `[CSV Data]` markers are ignored.
- **Code blocks are skipped.** Lines between ` ``` ` or `~~~` fences are never headings, so a `# comment` in a code example no longer replaces the real section name. A fence that is never closed is treated as ordinary text, so a stray marker cannot hide every later heading. Code pasted without fences cannot be recognised: its `#` comments are still read as headings.
- **Long headings.** A Markdown or DOCX heading over 120 characters ends the previous label. Chunks starting there or below it get no section label until the next recognised heading. Re-upload affected files to remove stale labels such as “Germany” on French refund terms.
- **Re-upload existing documents.** Section labels are computed at upload. Documents uploaded before labels existed have none, and documents uploaded before paths and code-block skipping were added keep their old label (nearest heading only, possibly a code comment). Delete and upload them again to fix both vector search and reranking. For documents with no label, reranking already uses the stored file name.

---

## 📊 Evaluation

An offline, deterministic harness lives in `rag_eval/`. It needs no API keys and makes no network calls.

- **Corpus**: 50 fictional documents rendered from a known fact table, with 100 questions that each have an exact answer and one gold document (the RIKER approach, arXiv:2601.08847). All entities are invented.
- **Chunking**: uses the app's own `chunk_text`.
- **Metrics**: recall@k, MRR, context precision@k, a lexical faithfulness proxy (every content token and number in an answer sentence must appear in the retrieved context), and exact-match answer accuracy.
- **No-context ablation**: retrieval is turned off to show that faithfulness on its own can be misleading.

```bash
python -m rag_eval.run --k 3 --min-recall 0.9   # exits 1 if recall@3 < 0.9 (CI gate)
python -m pytest -q
```

Results of the retrieval-strategy sweep (extractive reader, chunk size 140, overlap 20). "Dense" is an offline TF-IDF cosine stand-in (word + char 4-grams), not a learned embedding. Hybrid uses Reciprocal Rank Fusion (Cormack et al., SIGIR 2009, k=60):

| Config | Recall@3 | MRR | Context precision@3 | Faithfulness | Answer accuracy |
|---|---|---|---|---|---|
| BM25 + extractive reader | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 |
| TF-IDF cosine (dense stand-in) | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 |
| Hybrid RRF (BM25 + TF-IDF) | 1.000 | 1.000 | 0.667 | 1.000 | 1.000 |
| No-context ablation | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

How to read these results:
- The corpus is synthetic and easy, so these numbers check that the harness works. They do not measure how the production stack performs. The production stack is OpenAI embeddings, then Pinecone, then a Cohere reranker, then GPT-4o-mini. It needs paid APIs, so it is not run here. Any callable `(query, k) -> [(chunk_id, text)]` can be passed in as a retriever.
- All three strategies hit the ceiling, so this corpus does not separate them. A harder corpus (paraphrased questions, near-duplicate distractors) is needed before the sweep can rank strategies.
- At `--k 1`, recall@1 is still 1.000 but answer accuracy falls to 0.500. Recall is scored per document, and half the time the top chunk is the gold document's chunk that does not hold the answer. Chunk-level relevance labels would expose this.
- Context precision tops out at about 0.67. Each document is split into two chunks, and only one of them holds the answer.
- The no-context run abstains, so it scores perfect faithfulness and zero accuracy. Always report faithfulness alongside accuracy and recall.
- Faithfulness here is a lexical proxy, not an LLM judge. It is strict on numbers, and a test (`tests/test_rag_eval.py`) checks that it catches a one-digit "plausible but wrong" change.

### Production pipeline tests (`tests/test_chat_service.py`)

The real `chat_service` path (embed, Pinecone query, score threshold, Cohere rerank, GPT, SSE streaming) is tested offline. The OpenAI, Pinecone and Cohere SDKs are replaced with stubs, so no paid API is called. The tests check that the context follows the rerank order, that low-score matches never reach the reranker or the LLM, the event order of the SSE stream (`sources`, `token`..., `done`/`error`), and how errors are wrapped. They also check that the score shown for each source is the reranker's score. Before this change it showed the pre-rerank cosine score, which could disagree with the displayed order.

### Hard corpus (`--corpus hard`)

The easy corpus cannot rank strategies, so a harder variant is included. Each gold document gets a near-duplicate distractor ("Annex Point, a separate settlement near <city>") that names the city just as often but gives plausible wrong figures (+113 years, +4321 people). The questions are paraphrased ("When did X come into existence?", "How many residents live in X?"), so the only word they share with the answer sentence is the city name.

`python -m rag_eval.run --corpus hard --k 1` (chunk size 140, overlap 20):

| Config | Recall@1 | MRR | Context precision@1 | Faithfulness | Answer accuracy |
|---|---|---|---|---|---|
| BM25 + extractive reader | 0.900 | 0.900 | 0.900 | 1.000 | 0.400 |
| TF-IDF cosine (dense stand-in) | 0.820 | 0.820 | 0.820 | 1.000 | 0.400 |
| Hybrid RRF (BM25 + TF-IDF) | 0.900 | 0.900 | 0.900 | 1.000 | 0.400 |
| No-context ablation | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 |

At k=3 the MRR is 0.950 for BM25 and hybrid and 0.910 for TF-IDF, and recall@3 is 1.000 for all three.

How to read these results:
- BM25 and TF-IDF now separate. On name-only lexical matching, TF-IDF cosine is fooled by the distractor more often than BM25 is. The paired comparison below puts an interval on that gap.
- The hybrid row matches BM25 only because BM25 is listed first in the fusion. It is not evidence that fusion helps (see "Hybrid RRF at k=1" below).
- Faithfulness stays at 1.000 while accuracy falls to 0.400. The reader quotes the context faithfully, but that context is the wrong sentence or the distractor. This is the plausible-but-wrong failure: a faithfulness score alone would hide it.
- The accuracy limit is mostly the reader, not retrieval. With paraphrased questions, a lexical reader cannot tell which sentence answers them. An LLM reader is the intended fix. It needs to be benchmarked with a mocked or recorded client.
- This corpus is still synthetic and small. These figures do not predict production performance.

**The ranking depends on chunk size.** The same command with other `--chunk-size` values (overlap 20):

| Chunk size | Chunks | BM25 recall@1 | TF-IDF recall@1 | BM25 accuracy | TF-IDF accuracy |
|---|---|---|---|---|---|
| 100 | 301 | 1.000 | 1.000 | 0.170 | 0.500 |
| 120 | 250 | 1.000 | 1.000 | 0.500 | 0.500 |
| 140 (default) | 240 | 0.900 | 0.820 | 0.400 | 0.400 |
| 160 | 192 | 0.500 | 0.160 | 0.080 | 0.080 |
| 200 | 141 | 1.000 | 0.970 | 0.500 | 0.490 |

Scores swing because the documents are short and share one template, so a small size change moves the same boundary in every document. Do not read the 140 row as a general BM25 advantage, or this table as chunk-size advice. The default was 120 until the chunker was fixed: the old chunker let "120" grow to 140, so 140 keeps the same chunk boundaries and reproduces the retrieval tables above exactly.

### Are the differences real? (paired comparison)

The tables above show means only. `rag_eval/compare.py` puts an interval on each difference, using the fact that every retriever answers the same questions:

```bash
python -m rag_eval.compare --corpus hard --k 1 --chunk-sizes 100 120 140 160 200
```

- **Interval**: 95% percentile bootstrap, 10,000 resamples, fixed seed. It resamples cities, not questions, because the two questions about a city are not independent.
- **p**: a paired test that randomly flips the sign of each city's difference.
- **Separated** means the interval excludes zero *and* p < 0.05. The bootstrap alone is too lenient when few cities differ: 4 cities out of 50, all in one direction, are enough to exclude zero, although the exact sign-flip p is 0.125.

BM25 minus TF-IDF, hard corpus, k=1:

| Chunk size | Recall@1 difference | 95% interval | Cities won / lost / tied | p | Separated? |
|---|---|---|---|---|---|
| 100 | +0.000 | [+0.000, +0.000] | 0 / 0 / 50 | 1.000 | no |
| 120 | +0.000 | [+0.000, +0.000] | 0 / 0 / 50 | 1.000 | no |
| 140 (default) | +0.080 | [+0.030, +0.130] | 8 / 0 / 42 | 0.008 | yes |
| 160 | +0.340 | [+0.240, +0.440] | 42 / 8 / 0 | <0.001 | yes |
| 200 | +0.030 | [+0.000, +0.080] | 2 / 0 / 48 | 0.497 | no |

How to read these results:
- The BM25 advantage at the default size is more than question-sampling noise. The 0.030 gap at size 200 rests on 2 cities and should not be read as a difference.
- The interval covers the choice of cities only. It does not cover the choice of chunk size, which moves the gap from 0.000 to 0.340, far outside the interval at 140. A separated result at one setting is not a general ranking.
- Answer accuracy points the other way at size 100, where TF-IDF leads by 0.330 (interval 0.260 to 0.390). It is not separated at the other four sizes.
- A [0, 0] interval means the two retrievers scored the same on every city in this corpus. It does not prove they are equivalent.
- The documents share one template, so the cities are more alike than real documents would be. Expect wider intervals on real data. The p-values are not corrected for the number of comparisons.

**Hybrid RRF at k=1 copies whichever retriever is listed first.** When BM25 and TF-IDF disagree on the top chunk here, they swap the same two chunks. Both chunks then get the same fused score, and the tie goes to the first retriever:

| Chunk size | Questions where the top chunk differs | Tied fused scores | Recall@1, BM25 first | Recall@1, TF-IDF first |
|---|---|---|---|---|
| 140 | 8 | 8 | 0.900 | 0.820 |
| 160 | 50 | 50 | 0.500 | 0.160 |
| 200 | 3 | 3 | 1.000 | 0.970 |

This corpus therefore cannot show whether fusion helps at k=1. An earlier version of this README said that RRF "recovers BM25's ranking"; that was this tie-break. Weighted fusion or a third retriever would break the ties.

### How much recall depends on breaking ties?

Run `python -m rag_eval.ties` for the hard corpus (100 questions, chunk size 140, overlap 20). The audit keeps each retriever's scores fixed and varies only the order of chunks with exactly equal scores at the cutoff.

| Retriever | Observed recall@1 | Uniform ties | Worst | Best | Sensitive questions |
|---|---|---|---|---|---|
| BM25 | 0.900 | 0.900 | 0.900 | 0.900 | 0 |
| TF-IDF | 0.820 | 0.820 | 0.820 | 0.820 | 0 |
| Hybrid | 0.900 | 0.860 | 0.820 | 0.900 | 8 |

BM25-first fusion gets all eight sensitive questions right. Uniformly shuffling the tied chunks would cost four correct document hits on average. With `python -m rag_eval.ties --k 3`, all three reach 1.000 document recall under every tie order.

The bounds choose the least or most favorable order per question. A question is sensitive if these choices change whether the gold document appears. For uniform ties, a gold chunk above the tie guarantees a hit. Otherwise, with **s** slots left, **n** tied chunks and **m** of them from other documents, the hit probability is `1 - C(m,s) / C(n,s)`, counting subsets without replacement. Hybrid keeps its original candidate pool and input ranks fixed. These results measure final ranking sensitivity on synthetic data only.

### Unanswerable questions and the score threshold

The app refuses to answer when no chunk scores at least `score_threshold`. This test asks whether such a gate can tell "the answer is not in the index" from "the answer is here". It deletes the gold documents of 20 of the 50 cities, keeps their questions, and checks that none of the deleted answers appears anywhere in the remaining text. Removing evidence and checking for leaks is the approach of [arXiv:2612.28091](https://arxiv.org/abs/2612.28091), which applied it to PubMedQA.

There are two conditions: the city's "Annex Point" look-alike document stays in the index, or it is removed too.

```bash
python -m rag_eval.unanswerable --draws 20 --k 3
python -m rag_eval.unanswerable --curve tfidf  # threshold sweep
```

Hard corpus, k=3, mean over 20 seeded choices of removed cities. Each draw tunes a threshold separately for each method on half the cities and reports outcomes on the other half. Each group of outcome columns uses all held-out questions of that class as its denominator.

| Retriever | Look-alike | Answerable correct | Answerable wrong | Answerable refused | Unanswerable wrong | Unanswerable refused |
|---|---|---|---|---|---|---|
| BM25 | removed | 0.362 | 0.638 | 0.000 | 0.000 | 1.000 |
| TF-IDF cosine | removed | 0.397 | 0.603 | 0.000 | 0.000 | 1.000 |
| Hybrid RRF | removed | 0.362 | 0.638 | 0.000 | 0.000 | 1.000 |
| Hybrid RRF / TF-IDF gate | removed | 0.362 | 0.638 | 0.000 | 0.000 | 1.000 |
| BM25 | kept | 0.362 | 0.568 | 0.070 | 0.595 | 0.405 |
| TF-IDF cosine | kept | 0.378 | 0.602 | 0.020 | 0.223 | 0.778 |
| Hybrid RRF | kept | 0.397 | 0.603 | 0.000 | 1.000 | 0.000 |
| Hybrid RRF / TF-IDF gate | kept | 0.378 | 0.602 | 0.020 | 0.223 | 0.778 |

The hybrid variant takes the top three RRF hits, filters each by its own TF-IDF cosine similarity, and passes the survivors to the reader in fused order. The CLI also reports the ungated false answer rate and AUROC, the probability that the best gate score among an answerable question’s hits beats that of an unanswerable question, with ties counting half.

Threshold sweep for TF-IDF cosine with look-alikes kept (all cities, 10 draws pooled):

| Threshold | False answers | False refusals | Answer accuracy |
|---|---|---|---|
| 0 | 1.000 | 0.000 | 0.410 |
| 0.1 | 1.000 | 0.000 | 0.410 |
| 0.5 | 1.000 | 0.000 | 0.410 |
| 0.6 | 0.772 | 0.000 | 0.410 |
| 0.62 | 0.398 | 0.000 | 0.410 |
| 0.64 | 0.230 | 0.078 | 0.342 |
| 0.66 | 0.230 | 0.438 | 0.113 |
| 0.7 | 0.230 | 0.822 | 0.000 |
| 0.8 | 0.000 | 1.000 | 0.000 |

How to read these results:
- A score gate looks perfect until the index holds a similar document. With one look-alike per city, no tuned gate removes all the false answers. Test refusal with look-alikes present.
- For BM25, unanswerable questions tend to score *higher* than answerable ones. Deleting the gold document makes the city's name rarer, which raises its IDF weight and so the look-alike's score.
- Fused RRF scores cannot drive this gate here. They depend only on rank, so the top hit scores about the same whether or not it is relevant. With look-alikes kept, gating the same RRF ranking on TF-IDF cosine cuts wrong answers to unanswerable questions from 100% to 22.3%, while correct answers to answerable questions fall from 39.7% to 37.8%. It matches TF-IDF alone on these outcomes.
- The useful range for TF-IDF is narrow: about 0.62 here, and accuracy collapses by 0.66. A threshold has to be tuned per retriever and per corpus.
- These thresholds do **not** transfer to production, where `score_threshold = 0.1` applies to OpenAI embedding similarities. That value is still untested and was left unchanged. Testing it needs a paid run with real embeddings.
- The 1.000 and 0.000 "no gate" rates partly reflect the extractive reader, which answers whenever a sentence shares a word with the question. An LLM told to use only the context may refuse some of these. The questions are also templated, so scores take few distinct values and small differences mean little.

### Follow-up questions: what should be searched for?

`rag_eval/follow_up.py` runs 20 two-turn conversations. In 10, the second turn refers back to the city ("And how many people live there?"). In 5, it names a new city but leaves out what is asked ("What about Velumbar?"). In 5, it is a complete question about a new city.

```bash
python -m rag_eval.follow_up          # offline
python -m rag_eval.follow_up --live   # adds the app's own rewriter; 20 paid OpenAI calls
```

BM25, easy corpus, k=1:

| Search text | Recall@1, refers back (10) | Recall@1, incomplete (5) | Recall@1, new topic (5) | Answer accuracy | Old city searched after a change of city |
|---|---|---|---|---|---|
| Follow-up as typed (old behaviour) | 0.00 | 1.00 | 1.00 | 0.30 | 0.00 |
| Earlier question added | 1.00 | 0.00 | 0.40 | 0.25 | 1.00 |
| Earlier question and answer added | 1.00 | 0.00 | 0.00 | 0.00 | 1.00 |
| Standalone rewrite, written by hand | 1.00 | 1.00 | 1.00 | 0.55 | 0.00 |

How to read these results:
- **The rewrites in this table were written by hand.** They show what a correct rewrite is worth, not how often GPT-4o-mini writes one. That needs `--live`, which has not been run. It prints every rewrite so they can be checked.
- Pasting the earlier turn in front fixes questions that refer back, but breaks changes of topic: the search goes to the old city. Neither simple option handles both.
- Recall alone hides the incomplete questions. "What about Velumbar?" finds the right document as typed, but the reader cannot tell what was asked.
- At k=3 the hand-written rewrite reaches 1.00 recall and 1.00 accuracy. Pasting reaches 1.00 recall too, but its accuracy is 0.15 or lower. Part of that is the lexical reader, which likes to quote the old city; an LLM might cope better.
- The rewrite does not win everywhere. On `--corpus hard` at k=1 it scores 0.50 on questions that refer back, against 0.80 to 1.00 for pasting, because look-alike documents take the top spot. At k=3 it is back to 1.00.
- There are only 20 templated conversations, so one conversation moves a 5-question column by 0.20. Small gaps mean nothing.

### Does adding the file name and heading help search?

`rag_eval/contextual_chunks.py` tests 37 synthetic documents and 77 questions across five cases in one index:
- **Handbooks (10)**: ten near-identical company handbooks (`alderworks_handbook.pdf` … `juniperbay_handbook.pdf`). Each names the company once in the opening intro, while the notice period sits in a later chunk that does not repeat the company name.
- **Headings (6)**: one multi-section guide (`shared_benefits_guide.pdf`) whose duration sentences sit in continuation chunks after their section headings (`## Parental Leave`, `## Study Leave`, …).
- **Opaque names (6)**: self-contained facts in files with unhelpful names (`scan_004.pdf`, `IMG_20260412.pdf`, …), to check that prepending a useless file name does not hurt.
- **Misleading names (5)**: the real answer lives in an opaque file (`scan_021.pdf` … `scan_025.pdf`), while another file whose name mentions the same company (`cobalt_systems_parking_memo.pdf`) discusses a different topic.
- **Nested sections (50)**: ten customer guides, each with the same `### Refunds` subsection under Germany, France, Spain, Italy and Poland. The refund period sits in a chunk that names neither the country nor the guide.

Scoring is passage-level Recall@3: a hit counts only if the chunk is from the gold file *and* contains the gold answer value (returning a handbook's cover page does not count).

```bash
python -m rag_eval.contextual_chunks --k 3 --chunk-sizes 300 500 1000
```

| Chunk size | Retriever | Indexed text | Handbooks R@3 (10) | Headings R@3 (6) | Opaque names R@3 (6) | Misleading names R@3 (5) | Nested sections R@3 (50) |
|---|---|---|---|---|---|---|---|
| 300 | BM25 | Plain chunk | 0.30 | 0.50 | 1.00 | 1.00 | 0.00 |
| 300 | TF-IDF | Plain chunk | 0.20 | 0.33 | 1.00 | 1.00 | 0.00 |
| 300 | BM25 | File name | 1.00 | 0.50 | 1.00 | 1.00 | 0.20 |
| 300 | TF-IDF | File name | 1.00 | 0.33 | 1.00 | 1.00 | 0.20 |
| 300 | BM25 | File name + nearest heading | 1.00 | 1.00 | 1.00 | 1.00 | 0.20 |
| 300 | TF-IDF | File name + nearest heading | 1.00 | 1.00 | 1.00 | 1.00 | 0.20 |
| 300 | BM25 | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 300 | TF-IDF | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 500 | BM25 | Plain chunk | 0.30 | 0.33 | 1.00 | 1.00 | 0.00 |
| 500 | TF-IDF | Plain chunk | 0.20 | 0.33 | 1.00 | 1.00 | 0.00 |
| 500 | BM25 | File name | 1.00 | 0.33 | 1.00 | 1.00 | 0.00 |
| 500 | TF-IDF | File name | 1.00 | 0.33 | 1.00 | 1.00 | 0.38 |
| 500 | BM25 | File name + nearest heading | 1.00 | 1.00 | 1.00 | 1.00 | 0.00 |
| 500 | TF-IDF | File name + nearest heading | 1.00 | 1.00 | 1.00 | 1.00 | 0.38 |
| 500 | BM25 | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 500 | TF-IDF | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 0.80 |
| 1000 | BM25 | Plain chunk | 0.30 | 0.33 | 1.00 | 1.00 | 0.00 |
| 1000 | TF-IDF | Plain chunk | 0.20 | 0.50 | 1.00 | 1.00 | 0.00 |
| 1000 | BM25 | File name | 1.00 | 0.33 | 1.00 | 1.00 | 0.20 |
| 1000 | TF-IDF | File name | 1.00 | 0.50 | 1.00 | 1.00 | 0.20 |
| 1000 | BM25 | File name + nearest heading | 1.00 | 1.00 | 1.00 | 1.00 | 0.20 |
| 1000 | TF-IDF | File name + nearest heading | 1.00 | 1.00 | 1.00 | 1.00 | 0.20 |
| 1000 | BM25 | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 1000 | TF-IDF | File name + full path | 1.00 | 1.00 | 1.00 | 1.00 | 0.62 |

How to read these results:
- **This corpus was built to show the problem.** Real OpenAI embeddings and Cohere reranking were not run and will give different numbers.
- **File name, heading and path solve different failures.** The file name brings the ten handbooks from 0.20–0.30 to 1.00, while leaving multi-section continuations inside one file at 0.33–0.50. Adding the nearest heading brings those continuations to 1.00 as well. When a subsection repeats under several parents, the nearest heading adds nothing over the file name (0.00–0.38 for both); the full path reaches 0.62–1.00.
- **Unhelpful and misleading file names did not regress here**, staying at 1.00 across all three chunk sizes and both retrievers (including at `--k 1`), with the full path as well.
- **The path finds the right section, not always the right passage in it.** Every chunk of a section carries the same path, so they compete. At `--k 1` the nested case reaches only 0.34–0.40 at chunk size 300 and 0.00 at 500 and 1,000. The app keeps three passages after reranking, so k=3 is the closer comparison.
- **The path has a cost at `--k 1` and chunk size 1,000.** TF-IDF Recall@1 on the handbooks drops from 0.80 (nearest heading) to 0.50 (full path), because the extra words dilute the company name. BM25 stays at 1.00, and both reach 1.00 by k=3.
- **Do not compare these numbers with earlier versions of this table.** All cases share one index, so adding the ten guides changed word weights and some scores in the other columns.

---

## 🧪 Tests and failure behaviour

`python -m pytest -q` covers the chunker, chunk context (`tests/test_chunk_context.py`), the evaluation harness (including the paired comparison, unanswerable-question, follow-up, and contextual-chunk suites), the chat pipeline, and index-health diagnostics (`tests/test_index_health.py`). The pipeline tests (`tests/test_chat_pipeline.py`) replace the OpenAI, Pinecone and Cohere SDKs with in-memory fakes, so they need no keys, make no network calls, and say nothing about answer quality. `tests/test_embedding_batches.py` embeds synthetic documents of 1.2 million characters through a fake client that enforces OpenAI's documented request limits; the real API was not called. `tests/test_answer_prompt.py` puts fake labels, tags and questions into documents and checks that each stays inside its own passage.

| Failure | Behaviour |
|---|---|
| `COHERE_API_KEY` unset, `cohere` not installed, or the rerank call fails or times out (10 s per attempt) | The question is still answered from the top 3 chunks in vector-search order. Failures are logged as warnings. `rerank_status` says why, and the page shows a note above the sources (see below). |
| Embedding or Pinecone call fails | `/query` returns HTTP 500. `/stream` sends an `error` event. |
| A document is too large for one embedding request (OpenAI allows 2,048 inputs and 300,000 tokens) | It is split over several requests. Size is counted in UTF-8 bytes, which can never underestimate tokens, so plain English takes about four times the minimum number of requests. |
| OpenAI returns fewer or more embeddings than chunks sent | The upload fails with HTTP 500 instead of silently dropping chunks. |
| Rewriting a follow-up fails, times out (10 s per attempt) or returns something unusable | The question is searched as typed and a warning is logged. |
| The answer names a file that is not one of its sources | The answer is still shown, with a warning that lists the name. |
| Search returns no usable passages | No LLM call is made. `/query` sets `no_answer_reason` (and `/stream` includes it in the `done` event) to one of `no_documents` (nothing ready yet, including uploads still processing), `index_missing_data` (database has ready chunks, but Pinecone has 0 vectors), or `no_match` (Pinecone has vectors, but none cleared `score_threshold`), with a matching message. |
| Pinecone is unreachable, its index stats fail, or the database has ready chunks while Pinecone has 0 vectors | `/api/health` reports `status: "degraded"` alongside `pinecone_vector_count` and `issues`, and the UI header shows **Degraded** or **Disconnected**. Uploads still in `processing` (or failed with `error`) do not trigger degraded status. |

`tests/test_frontend.py` opens the real web page in headless Chromium against a stub API. It shows, deletes and cites documents whose names contain quotes, HTML and script, and checks that each name is displayed exactly and that none of it runs. It also checks which earlier turns the page sends with a follow-up, and the note shown when sources were not reranked. It needs Chrome, Chromium, Brave or Edge (or a Playwright Chromium) and is skipped if none is found. Set `RAG_TEST_BROWSER` to choose the browser.

### Knowing when reranking did not run

An answer built on search order looks the same as one built on reranked passages. `/query` therefore returns `rerank_status`, and `/stream` sends it in the `done` event:

| `rerank_status` | Meaning | Note on the page |
|---|---|---|
| `reranked` | Cohere chose the order | none |
| `no_key` | `COHERE_API_KEY` is not set | In search order: no reranker is set up. |
| `not_installed` | The `cohere` package is missing | In search order: the reranker is not installed. |
| `timeout` | No reply in time, or an HTTP 408 or 504 reply | In search order: the reranker took too long. |
| `error` | Any other failure, including an empty reply | In search order: the reranker failed. |

It is null in `/query`, and absent from `done`, when no passage was found. The error text itself stays in the server log. The status says who chose the order, not whether the answer is good: the effect of reranking on answers has not been measured here.

---

## ⚙️ Configuration

| Variable | Purpose |
|----------|---------|
| `OPENAI_API_KEY` | Required. Embeddings and chat completions. |
| `PINECONE_API_KEY` | Required. Pinecone vector index. |
| `INDEX_NAME` | Pinecone index name (default `dev-rag-index`). |
| `COHERE_API_KEY` | Optional. Cohere reranker (`rerank-english-v3.0`). Without it, the top 3 chunks in vector-search order are used. |

See also `TECHNICAL_DOCS.md` and `docs/reranking-explainer.md`.
