# RAG Pipeline API

A FastAPI backend for upload-driven retrieval augmented generation. Uploaded files are extracted, semantically chunked with 20% overlap, embedded into ChromaDB, reranked with a cross-encoder, and answered through an OpenAI-compatible model API.


## Project Structure

```text
RAG_pipeline/
├── rag/
│   ├── main.py              # FastAPI app and routes
│   ├── service.py           # Upload and query orchestration
│   ├── chunking.py          # Semantic chunking with overlap
│   ├── vector_store.py      # ChromaDB persistence
│   ├── reranking.py         # Cross-encoder reranking
│   ├── cache.py             # Redis/SQLite answer cache
│   ├── llm.py               # OpenAI-compatible model client
│   └── document_loaders.py  # PDF, DOCX, and text extraction
├── data/uploads/            # Ignored uploaded files
├── storage/                 # Ignored Chroma/cache persistence
├── .env.example
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set your preferred model API:

```env
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=your-api-key
LLM_MODEL=gpt-4o-mini
```

Any OpenAI-compatible provider can be used by changing `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`.

## Run

```bash
uvicorn rag.main:app --reload
```

Open the API docs at `http://localhost:8000/docs`.

## API

Upload a file:

```bash
curl -X POST "http://localhost:8000/api/documents/upload" \
  -F "file=@example.pdf"
```

Ask a question:

```bash
curl -X POST "http://localhost:8000/api/query" \
  -H "Content-Type: application/json" \
  -d '{"question":"What is this document about?","document_id":"optional-document-id"}'
```

Repeated identical questions are returned from cache instantly until `CACHE_TTL_SECONDS` expires.
