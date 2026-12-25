# FinBase AI Customer Support Assistant (RAG)

An AI-powered FinTech Customer Support Assistant built with **FastAPI**, **ChromaDB**, **Sentence Transformers**, **Google Gemini (`google-genai`)**, and **React + Vite**. The system answers customer queries strictly from six official FinBase financial policy PDFs with verifiable section-level citations, multi-turn conversation memory, and deterministic abstention on out-of-scope questions.

---

## 1. Knowledge Base Coverage

All six supplied FinBase policy datasets are stored in `backend/data/` and indexed with category metadata:

| File | Category Metadata | Subject |
| :--- | :--- | :--- |
| `sample_1.pdf` | `fixed_deposits_wealth` | Fixed Deposits, Senior Citizen Rates, TDS (15G/15H), Mutual Funds, Digital Gold & Exclusions |
| `sample_2.pdf` | `payments_upi` | UPI Limits, 24-Hour PIN Reset Cooling Period, Auto-Reversal TAT (`T+2`) & Delay Compensation |
| `sample_3.pdf` | `credit_cards` | FinBase Neo, Luxe & Metal Tiers, Annual Fee Waivers, Forex Markup, APR & MAD |
| `sample_4.pdf` | `savings_banking` | Zero-Balance Savings Account, Tiered Interest Slabs, NEFT/IMPS/RTGS & ATM Fees |
| `sample_5.pdf` | `personal_loans` | Eligibility, CIBIL Minimums, Processing Fees, Part-Prepayment & Foreclosure Charges |
| `sample_6.pdf` | `kyc_security` | Minimum vs Full KYC, Accepted OVDs, Video KYC Prerequisites, Dormancy & Zero-Liability Fraud |

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Ingestion ["Offline / Startup Ingestion Pipeline"]
        PDFs["6 FinBase PDFs<br/>(backend/data/)"] --> Loader["PyMuPDF + pdfplumber<br/>(Text & Structured Tables)"]
        Loader --> Prep["Preprocessing<br/>(Rupee Fix & Line Unwrap)"]
        Prep --> Chunk["Section-Aware Chunking<br/>(700 chars / 100 overlap)"]
        Chunk --> EmbedDoc["all-MiniLM-L6-v2<br/>Embeddings"]
        EmbedDoc --> Chroma[("Persistent ChromaDB<br/>SHA-256 Deduplication")]
    end

    subgraph Query ["Online Query & Grounded RAG Pipeline"]
        UI["React + Vite UI"] -->|POST /api/chat| API["FastAPI Backend"]
        API --> Mem["Session Memory &<br/>Follow-up Rewriter"]
        Mem --> Ret["Hybrid Retriever<br/>(Category Routing + Threshold)"]
        Chroma --> Ret
        Ret -->|Pass Threshold| LLM["Gemini Grounded Prompt<br/>(Structured JSON Output)"]
        Ret -->|Below Threshold| Abstain["Safe Abstention<br/>(grounded=false)"]
        LLM -->|is_answerable=true| Cite["Metadata-Only Citations<br/>(document, section, page)"]
        LLM -->|is_answerable=false| Abstain
        Cite --> UI
        Abstain --> UI
    end
```

---

## 3. Key Technical Decisions

### PDF Extraction & Preprocessing (`document_loader.py`, `preprocessing.py`)
- **Dual-Engine Extraction:** Combines `pymupdf` (`get_text("blocks")` for layout-ordered prose) with `pdfplumber` (`find_tables()` for accurate column-aligned table extraction), excluding table bounding boxes from prose extraction to eliminate duplicate garbled cells.
- **Multi-Page Table Continuation:** Automatically detects tables that span page breaks (e.g., `sample_1.pdf` p.5–6, `sample_2.pdf` p.2–3 and p.5–6, `sample_4.pdf` p.8–9, `sample_6.pdf` p.3–4) and carries forward column headers.
- **Broken Rupee Glyph Repair:** PyMuPDF extracts the missing rupee glyph in these PDFs as `I` before digits (`I1,000`) while `pdfplumber` extracts it as `n` before digits (`n1,000`), and viewers may render `■`. The preprocessor normalizes these back to `₹` while preserving all numbers, `%`, `GST`, `T+2`, and policy codes intact.

### Chunking, Embeddings & Vector Store (`chunking.py`, `embeddings.py`, `vector_store.py`)
- **Section-Aware Chunking:** Uses `RecursiveCharacterTextSplitter` (`chunk_size=700`, `chunk_overlap=100`) while tracking active section headings across page boundaries, keeping FAQ Q&A pairs intact, and serializing table rows as `Column: Value | ...` lines so every chunk preserves column context.
- **Embeddings & Deduplication:** Uses `sentence-transformers/all-MiniLM-L6-v2` (384-dim normalized vectors) stored in persistent ChromaDB (`backend/vector_store`) with SHA-256 `file_hash` checks so restarts never re-index unchanged PDFs.

### Hybrid Retrieval, Grounding & Safeguards (`retriever.py`, `llm_service.py`)
- **Hybrid Ranking & Clone Deduplication:** The supplied PDFs repeat similar boilerplate clauses (Sections 6–20) and cycle FAQ templates (`Q001`–`Q100`) 10 times. The retriever fetches a wide candidate pool, filters out Table-of-Contents stubs, deduplicates repeated FAQ clones by normalized headline fingerprint, ranks with cosine similarity + lexical token overlap + gentle table tiebreaker, and routes single-category or multi-category queries cleanly.
- **Dual-Layer Hallucination Prevention:**
  1. Off-topic queries failing `similarity_threshold=0.35` abstain immediately before calling the LLM.
  2. Domain-adjacent unsupported queries (e.g., *"30-year home loan"*) pass into Gemini with structured JSON output (`_GroundedLLMOutput`) and strict grounding rules; if `is_answerable=false`, the API returns `grounded: false` and `sources: []`.
- **Strict Metadata Citations:** Source references (`document`, `section`, `page`) are constructed in Python exclusively from retrieved ChromaDB metadata—never generated by the LLM.
- **Prompt Injection Defense & Session Memory:** Customer queries and retrieved chunks are isolated inside XML-style data tags, and multi-turn follow-ups (e.g., *"What about senior citizens?"*) are rewritten into standalone retrieval queries before searching ChromaDB.
- **Voice Assistant (`useVoiceAssistant.js`, `/api/transcribe`):** Uses standard browser `MediaRecorder` + backend Gemini multimodal transcription (`POST /api/transcribe`) for cross-browser voice input without external Google Speech API dependency errors, paired with browser `speechSynthesis` playback (`Auto-Speak` toggle and per-message `Listen` / `Stop`).

---

## 4. Project Structure

```text
finbase-customer-support-assistant/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, CORS, lifespan auto-indexing, error handlers
│   │   ├── config.py                # Typed Pydantic settings & PDF category mapping
│   │   ├── routes/chat.py           # POST /api/chat, DELETE /api/chat/{id}, POST /api/transcribe
│   │   ├── schemas/chat_schema.py   # ChatRequest, ChatResponse, SourceReference, Transcribe schemas
│   │   ├── services/
│   │   │   ├── document_loader.py   # PyMuPDF + pdfplumber extraction
│   │   │   ├── preprocessing.py     # Rupee symbol fix & line-wrap cleaning
│   │   │   ├── chunking.py          # Section/FAQ/table-aware chunker
│   │   │   ├── embeddings.py        # SentenceTransformer all-MiniLM-L6-v2
│   │   │   ├── vector_store.py      # Persistent ChromaDB + SHA-256 deduplication
│   │   │   ├── retriever.py         # Hybrid search, category routing & threshold
│   │   │   └── llm_service.py       # google-genai grounded generation & memory
│   │   └── evaluation/
│   │       ├── test_questions.json  # 25-question evaluation suite
│   │       └── evaluate.py          # Retrieval & generation metrics runner
│   ├── data/                        # sample_1.pdf .. sample_6.pdf
│   ├── tests/                       # Pytest unit & FastAPI integration suite
│   ├── vector_store/                # Persistent ChromaDB directory
│   ├── ingest.py                    # Standalone ingestion CLI
│   ├── test_rag_cli.py              # Quick CLI verification script
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── components/              # Header, Sidebar, CategoryGrid, ChatWindow, ChatMessage, ChatInput, SourceReferences, etc.
│   │   ├── data/categories.js       # 6 FinBase product categories & starter prompts
│   │   ├── hooks/useVoiceAssistant.js # MediaRecorder STT + Web Speech API TTS hook
│   │   ├── services/api.js          # Fetch client for /api/chat, /api/transcribe & health check
│   │   ├── App.jsx
│   │   └── index.css
│   ├── package.json
│   ├── vercel.json                  # SPA rewrite rules
│   └── .env.example
├── EVALUATION_RESULTS.md            # Generated RAG evaluation report
├── render.yaml                      # Render backend deployment blueprint
└── README.md
```

---

## 5. Local Setup & Running Instructions

### Prerequisites
- Python 3.11+ (tested on Python 3.13)
- Node.js 18+ LTS & npm
- A Google Gemini API key

### Environment Variables

1. **Backend (`backend/.env`):** Copy `backend/.env.example` to `backend/.env` and set your API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
VECTOR_DB_PATH=./vector_store
CHROMA_COLLECTION_NAME=finbase_knowledge_base
DATA_DIR=./data
FRONTEND_URL=http://localhost:5173
CHUNK_SIZE=700
CHUNK_OVERLAP=100
RETRIEVAL_TOP_K=4
RETRIEVAL_SIMILARITY_THRESHOLD=0.35
MAX_HISTORY_TURNS=6
```

2. **Frontend (`frontend/.env`, optional for local dev):** Copy `frontend/.env.example` to `frontend/.env`:

```env
VITE_API_URL=http://127.0.0.1:8000
```

### Run Backend

```bash
cd backend
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
# source venv/bin/activate

pip install -r requirements.txt

# 1. Ingest all 6 PDFs into ChromaDB (1,189 chunks)
python ingest.py

# 2. Run FastAPI server
uvicorn app.main:app --reload --port 8000
```

Interactive API docs are available at `http://127.0.0.1:8000/docs`.

### Run Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### Run Tests & Evaluation

```bash
# Unit & API tests (from repo root)
backend\venv\Scripts\pytest.exe backend\tests\ -v

# 25-question live RAG evaluation (writes EVALUATION_RESULTS.md)
backend\venv\Scripts\python.exe backend\app\evaluation\evaluate.py
```

---

## 6. API Endpoints

- `GET /` — Health check returning `{"status": "ok", "service": "FinBase RAG Assistant"}`
- `POST /api/chat`
  - Request: `{"question": "What is the foreclosure charge before 24 months?", "conversation_id": "session_001"}`
  - Response:
    ```json
    {
      "answer": "According to FinBase Personal Loan Policy Section 4.2 and Section 6.2, the applicable foreclosure charge is 3% of the outstanding principal balance plus 18% GST.",
      "sources": [
        {
          "document": "sample_5.pdf",
          "section": "Section 6.2: Foreclosure Charges & Rules",
          "page": 3
        }
      ],
      "grounded": true,
      "confidence": 0.8002
    }
    ```
- `DELETE /api/chat/{conversation_id}` — Clears conversation memory for a session.
- `POST /api/transcribe` — Accepts base64-encoded microphone audio (`{"audio_base64": "...", "mime_type": "audio/webm"}`) and returns `{"transcript": "..."}` via Gemini multimodal transcription (`EMPTY` silence/noise returns `""`).

---

## 7. RAG Evaluation Results

Evaluated across 25 test cases in [`backend/app/evaluation/test_questions.json`](backend/app/evaluation/test_questions.json) (21 answerable queries spanning direct factual/numerical, conditional, exclusion policy, and multi-turn follow-up cases across all 6 PDFs, plus 4 out-of-scope abstention cases). Full per-question breakdown is recorded in [`EVALUATION_RESULTS.md`](EVALUATION_RESULTS.md).

| Metric | Score | Scope |
| :--- | :---: | :--- |
| **Precision@4** | **90.48%** | Retrieval relevance across 21 answerable queries |
| **Recall@4** | **100.00%** | Expected PDF coverage in top-4 chunks |
| **Mean Reciprocal Rank (MRR)** | **1.0000** | Rank quality of first relevant chunk |
| **Answer Correctness** | **100.00%** | Grounded & exact financial values/conditions matched |
| **Citation Accuracy** | **100.00%** | Correct source PDF metadata attached |
| **Abstention Rate** | **100.00%** | Safe refusal on 4 out-of-scope queries |
| **Overall Test Pass Rate** | **25/25 (100.00%)** | End-to-end RAG evaluation suite |

### Configuration Rationale
- **Chunking (`chunk_size=700`, `chunk_overlap=100`):** Large enough to keep multi-row fee/interest tables and FAQ Q&A pairs together with their section headings, while keeping chunks tight enough to maintain `90.48%` `Precision@4`.
- **Retrieval (`top_k=4`, `similarity_threshold=0.35`):** `top_k=4` captures both primary policy sections and FAQ corroboration (`100.00%` `Recall@4` across single-product and comparison queries), while the `0.35` cosine similarity threshold filters completely off-topic requests before invoking Gemini.
- **Dynamic Metadata Routing + Hybrid Scoring:** Single-product queries route to the detected `category`, whereas multi-product comparisons bypass category locks to search across all 6 PDFs cleanly.

---

## 8. Deployment

- **Backend (Render):** Defined in [`render.yaml`](render.yaml) (`rootDir: backend`, `uvicorn app.main:app --host 0.0.0.0 --port $PORT`). On startup, FastAPI's `lifespan` hook checks `VectorStoreService.count()` and automatically runs `ingest_pdfs()` from `backend/data/*.pdf` if the vector store is empty or missing after an ephemeral container restart. Set `GEMINI_API_KEY` and `FRONTEND_URL` in Render environment variables.
- **Frontend (Vercel):** Set Root Directory to `frontend`, set `VITE_API_URL` to your deployed Render URL, and deploy. [`frontend/vercel.json`](frontend/vercel.json) handles SPA route rewrites.
- **Public Deployment URLs:** Add your deployed frontend (`https://<your-app>.vercel.app`) and backend (`https://<your-api>.onrender.com`) URLs here after publishing.

---

## 9. Limitations & Future Improvements

### Current Limitations
- **Ephemeral In-Memory Session History:** Conversation history (`ConversationMemory`) is stored in-memory per backend worker process, so active follow-up context resets on container restart.
- **English-Optimized Embeddings:** `all-MiniLM-L6-v2` performs best on English queries; mixed Hinglish phrasing can lower top-4 recall on sub-clauses even when English facts exist in the index.
- **Free-Tier LLM Rate Limits:** Rapid consecutive query bursts can trigger Gemini API retry backoffs, adding latency.

### Future Improvements
- **Persistent Session Store:** Back conversation memory with Redis or PostgreSQL/SQLite for multi-worker deployments.
- **Multilingual / Hinglish Query Normalization:** Translate or expand non-English/Hinglish queries to English policy terminology prior to vector retrieval, or adopt a multilingual embedding model.
- **Cross-Encoder Reranking & Streaming:** Add an optional cross-encoder reranker over top-`10` hybrid candidates and stream grounded tokens over SSE (`StreamingResponse`).
