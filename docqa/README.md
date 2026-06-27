# Lumen — Document Intelligence

A full-stack RAG (Retrieval-Augmented Generation) app. Upload PDFs, Word docs, and text files, then ask questions — answered by Claude with cited sources.

## Architecture

```
lumen/
├── server.py          ← FastAPI backend (REST API + RAG engine)
├── docqa.sqlite       ← Your database (auto-created on first run)
├── uploads/           ← Stored document files
├── static/
│   └── index.html     ← Frontend UI
├── requirements.txt
├── start.sh           ← Mac/Linux launcher
└── start.bat          ← Windows launcher
```

## Your Custom Database (SQLite)

The app creates **3 tables** in `docqa.sqlite`:

| Table | What it stores |
|-------|----------------|
| `documents` | File metadata (name, size, type, chunk count) |
| `chunks` | Text segments + TF-IDF vectors (your vector DB!) |
| `queries` | Query history with answers and sources |

**No external vector DB required** — the vector search engine is built from scratch using TF-IDF + cosine similarity, all stored in SQLite.

## Setup

### Requirements
- Python 3.9+
- Anthropic API key (get one at https://console.anthropic.com)

### Mac / Linux
```bash
cd lumen
chmod +x start.sh
./start.sh
```

### Windows
```
Double-click start.bat
```

### Manual setup
```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn server:app --port 8000 --reload
```

Then open **http://localhost:8000**

## How it Works

### 1. Document Ingestion
- Upload a file → text extracted (PyPDF2 for PDF, python-docx for DOCX)
- Text split into **500-word chunks** with 80-word overlap
- Each chunk vectorized using **TF-IDF** (Term Frequency–Inverse Document Frequency)
- Vectors stored as JSON in SQLite `chunks` table

### 2. Query / Retrieval
- Your question is vectorized using the same TF-IDF approach
- **Cosine similarity** computed against all stored chunk vectors
- Top 6 most relevant chunks retrieved

### 3. Generation
- Retrieved chunks + your question sent to **Claude (claude-sonnet-4-20250514)**
- Claude answers using only the retrieved passages
- Answer returned with source document references

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/documents` | List all documents |
| POST | `/api/upload` | Upload a file |
| DELETE | `/api/documents/{id}` | Delete a document |
| POST | `/api/query` | Ask a question |
| GET | `/api/history` | Query history |
| GET | `/api/stats` | DB stats |

## Upgrading the Vector Engine

The current TF-IDF engine works well for keyword-rich queries. For semantic search (understanding meaning, not just words), you can upgrade to embeddings:

```python
# Replace build_tf_vector() with:
from anthropic import Anthropic
client = Anthropic()

def build_embedding(text: str) -> list[float]:
    # Use any embedding model (OpenAI, Cohere, sentence-transformers, etc.)
    # Store as JSON array in the vector column
    pass
```

Then replace `cosine_similarity` with numpy dot product on the embedding arrays.
