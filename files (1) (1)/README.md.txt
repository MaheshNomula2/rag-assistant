# GenAI RAG Assistant – TechCorp Support Bot

A production-grade Retrieval-Augmented Generation (RAG) chatbot that answers user questions from a custom knowledge base using **Claude** as the LLM and **sentence-transformers** for embeddings.

---

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAG ASSISTANT                           │
│                                                                 │
│  ┌──────────┐    HTTP     ┌────────────────────────────────┐   │
│  │ Frontend │ ──────────► │       FastAPI Backend           │   │
│  │ HTML/CSS │ ◄────────── │       (app/main.py)            │   │
│  │    JS    │    JSON     └───────────┬────────────────────┘   │
│  └──────────┘                         │                         │
│                                       ▼                         │
│                          ┌────────────────────────┐            │
│  INDEXING (startup)      │    RAG Orchestrator     │            │
│  ──────────────────      │     (services/rag.py)   │            │
│  docs.json               └──┬──────────┬───────────┘            │
│      │                      │          │                         │
│      ▼                      ▼          ▼                         │
│  Chunker ──► Embedder ► VectorStore  Session                    │
│  (chunker)  (embeddings)  (store.py) (session.py)               │
│                                       │                         │
│  QUERYING (per request)               ▼                         │
│  ──────────────────────    ┌─────────────────────┐             │
│  User Query                │   Retrieval Service  │             │
│      │                     │  Cosine Similarity   │             │
│      ▼                     │  Top-K + Threshold   │             │
│  Embed Query ──────────►  └──────────┬───────────┘             │
│                                       │                         │
│                                       ▼                         │
│                            ┌─────────────────────┐             │
│                            │   Prompt Builder     │             │
│                            │  Context + History   │             │
│                            │  + User Question     │             │
│                            └──────────┬───────────┘             │
│                                       │                         │
│                                       ▼                         │
│                            ┌─────────────────────┐             │
│                            │  Claude LLM API      │             │
│                            │  (Anthropic)         │             │
│                            └──────────┬───────────┘             │
│                                       │                         │
│                                       ▼                         │
│                                  Final Reply                    │
└─────────────────────────────────────────────────────────────────┘
```

---

## RAG Workflow Explanation

**RAG (Retrieval-Augmented Generation)** prevents the LLM from hallucinating by grounding its answers in real documents.

### Phase 1 – Indexing (runs once at startup)

1. **Load** `docs.json` (10 TechCorp support documents)
2. **Chunk** each document into ~120-word overlapping segments
3. **Embed** every chunk using `all-MiniLM-L6-v2` (sentence-transformers)
4. **Store** `{chunk_text, embedding_vector, metadata}` in an in-memory vector store

### Phase 2 – Querying (per user message)

1. **Embed** the user's question using the same model
2. **Cosine similarity** search against all stored chunk vectors
3. **Filter** results below the similarity threshold (0.35 default)
4. **Select** Top-3 chunks
5. **Build** a structured prompt: Context + History + Question
6. **Call** Claude API with `temperature=0.2` for factual answers
7. **Return** the reply with token count and chunk stats

---

## Embedding Strategy

- **Model**: `all-MiniLM-L6-v2` (sentence-transformers)
  - 384-dimensional dense vectors
  - Runs locally, no API key required
  - Fast inference (~10ms per chunk)
- **Batch processing**: All chunks embedded in one batch at startup
- **Storage**: Python list in memory (no external DB needed for this scale)

---

## Similarity Search Logic

Uses **Cosine Similarity** from `scikit-learn`:

```python
from sklearn.metrics.pairwise import cosine_similarity
score = cosine_similarity([query_vec], [doc_vec])[0][0]
```

- **Score range**: 0 (unrelated) → 1 (identical)
- **Threshold**: 0.35 — below this, a fallback is returned
- **Top-K**: 3 most relevant chunks are selected
- All scores are logged for debugging

Why cosine similarity?  
Cosine similarity measures the *angle* between vectors, not their magnitude — so it works well even when chunks vary in length.

---

## Prompt Design Reasoning

```
System:
  "You are a TechCorp support assistant.
   Answer ONLY from the provided context."

User turn:
  Context: [top-3 retrieved chunks]
  History: [last 5 conversation turns]
  Question: [user's message]
```

**Why this structure?**
- System prompt sets strict grounding rules
- Context comes before history so the LLM prioritises factual information
- History enables follow-up questions ("Where is that option?")
- `temperature=0.2` keeps answers factual and deterministic

---

## Project Structure

```
rag-assistant/
│
├── app/
│   ├── main.py              ← FastAPI app + lifespan (index build)
│   ├── routes/
│   │   └── chat.py          ← /api/chat + /health endpoints
│   ├── services/
│   │   ├── embeddings.py    ← sentence-transformers wrapper
│   │   ├── retrieval.py     ← cosine similarity search
│   │   ├── rag.py           ← orchestrates retrieve → prompt → LLM
│   │   ├── llm.py           ← Anthropic Claude API client
│   │   └── session.py       ← in-memory conversation history
│   ├── models/
│   │   └── schemas.py       ← Pydantic request/response models
│   ├── vectorstore/
│   │   └── store.py         ← in-memory vector store
│   ├── prompts/
│   │   └── templates.py     ← prompt templates
│   └── utils/
│       ├── chunker.py       ← document loading + chunking
│       └── indexer.py       ← indexing pipeline
│
├── frontend/
│   ├── index.html           ← chat UI
│   ├── styles.css           ← dark theme styling
│   └── app.js               ← session, API calls, UI logic
│
├── docs.json                ← knowledge base (10 documents)
├── requirements.txt
├── .env.example
└── README.md
```

---

## Setup Instructions

### 1. Clone & Install

```bash
git clone https://github.com/<your-username>/rag-assistant.git
cd rag-assistant

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

> **Note**: The first run downloads the `all-MiniLM-L6-v2` model (~90MB). Subsequent runs use the cached version.

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...your-key-here...
```

Get your key from: https://console.anthropic.com

### 3. Run the Server

```bash
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open the App

Visit: [http://localhost:8000](http://localhost:8000)

---

## API Reference

### `POST /api/chat`

```json
// Request
{
  "sessionId": "sess_abc123",
  "message": "How do I reset my password?"
}

// Response
{
  "reply": "You can reset your password by going to Settings > Security > Change Password...",
  "tokensUsed": 312,
  "retrievedChunks": 2
}
```

### `GET /health`

```json
{
  "status": "healthy",
  "docsLoaded": 10,
  "chunksIndexed": 14
}
```

---

## Deployment

### Render (Recommended – Free Tier)

1. Push code to GitHub
2. Go to [render.com](https://render.com) → New Web Service
3. Connect your repository
4. Set:
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add environment variable: `ANTHROPIC_API_KEY=your-key`

### Railway

```bash
railway init
railway up
railway variables set ANTHROPIC_API_KEY=your-key
```

---

## Evaluation Checklist

| Requirement | Implementation |
|---|---|
| RAG Architecture | ✅ Full pipeline: index → retrieve → prompt → LLM |
| Embedding Model | ✅ `all-MiniLM-L6-v2` (sentence-transformers) |
| Vector Storage | ✅ In-memory list with metadata |
| Cosine Similarity | ✅ `sklearn.metrics.pairwise.cosine_similarity` |
| Similarity Threshold | ✅ 0.35 default, configurable via `.env` |
| Top-K Retrieval | ✅ K=3, configurable |
| LLM Integration | ✅ Anthropic Claude (`claude-haiku`) |
| Prompt Design | ✅ Context + History + Question |
| Conversation History | ✅ Last 5 turns per session |
| Session Management | ✅ localStorage + server-side dict |
| Chat Frontend | ✅ HTML/CSS/JS with dark theme |
| Loading Indicator | ✅ Animated typing dots |
| Error Handling | ✅ API errors, timeouts, rate limits |
| Health Endpoint | ✅ `GET /health` |
| Input Validation | ✅ Pydantic + FastAPI |
| Token Logging | ✅ Returned in response + logged |
