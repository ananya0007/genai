"""
DocQA - Full-stack RAG server
Stack: FastAPI + SQLite (custom vector DB) + Ollama (local, no API key needed)
"""
import json, math, re, sqlite3, uuid, io
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import httpx

try:
    import PyPDF2
    HAS_PDF = True
except ImportError:
    HAS_PDF = False

try:
    from docx import Document as DocxDocument
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

BASE_DIR      = Path(__file__).parent
DB_PATH       = BASE_DIR / "docqa.sqlite"
UPLOAD_DIR    = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
CHUNK_SIZE    = 300
CHUNK_OVERLAP = 80
TOP_K         = 3

# ── LLM config — switch between Ollama and Groq ───────────────────
USE_OLLAMA  = True   # Set False to use Groq instead
OLLAMA_URL  = "http://localhost:11434/v1/chat/completions"
OLLAMA_MODEL= "llama3.2:1b"
GROQ_URL    = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL  = "llama-3.1-8b-instant"

def get_db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            size        INTEGER,
            filetype    TEXT,
            chunk_count INTEGER DEFAULT 0,
            created_at  TEXT DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS chunks (
            id     TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            seq    INTEGER,
            text   TEXT NOT NULL,
            vector TEXT NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
        );
        CREATE TABLE IF NOT EXISTS queries (
            id         TEXT PRIMARY KEY,
            question   TEXT NOT NULL,
            answer     TEXT,
            sources    TEXT,
            username   TEXT DEFAULT 'Anonymous',
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
        CREATE TABLE IF NOT EXISTS feedback (
            id         TEXT PRIMARY KEY,
            query_id   TEXT,
            rating     TEXT,
            comment    TEXT,
            username   TEXT DEFAULT 'Anonymous',
            created_at TEXT DEFAULT (datetime('now'))
        );
    """)
    conn.commit()
    conn.close()

STOP_WORDS = {
    'the','and','for','that','this','with','are','from','have','has','its',
    'was','were','been','they','their','but','not','can','will','all','one',
    'had','more','into','also','than','about','what','when','which','who',
    'how','our','your','you','she','his','her','it','be','by','do','so',
    'an','as','at','if','in','is','of','on','or','to','we','a'
}

def tokenize(text):
    return [w for w in re.sub(r'[^a-z0-9\s]', '', text.lower()).split()
            if len(w) > 2 and w not in STOP_WORDS]

def build_tf_vector(text):
    tokens = tokenize(text)
    if not tokens:
        return {}
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1
    total = len(tokens)
    return {t: c / total for t, c in freq.items()}

def cosine_similarity(v1, v2):
    keys = set(v1) | set(v2)
    dot = mag1 = mag2 = 0.0
    for k in keys:
        a, b = v1.get(k, 0.0), v2.get(k, 0.0)
        dot += a * b
        mag1 += a * a
        mag2 += b * b
    if not mag1 or not mag2:
        return 0.0
    return dot / (math.sqrt(mag1) * math.sqrt(mag2))

def extract_text(path, filename):
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext == 'txt':
        return path.read_text(errors='replace')
    if ext == 'pdf':
        if not HAS_PDF:
            raise HTTPException(400, "PyPDF2 not installed")
        text = []
        with open(path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text.append(page.extract_text() or '')
        return '\n'.join(text)
    if ext in ('docx', 'doc'):
        if not HAS_DOCX:
            raise HTTPException(400, "python-docx not installed")
        doc = DocxDocument(path)
        return '\n'.join(p.text for p in doc.paragraphs)
    raise HTTPException(400, f"Unsupported file type: .{ext}")

def chunk_text(text):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = ' '.join(words[i:i + CHUNK_SIZE])
        if chunk.strip():
            chunks.append(chunk)
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

SYSTEM_PROMPT = (
    "You are an expert document analyst. "
    "When answering questions always structure your response as follows:\n"
    "SUMMARY: A concise 2-3 sentence summary.\n"
    "KEY POINTS:\n- Point one\n- Point two\n- Point three\n"
    "DETAILS: Any important additional context.\n"
    "SOURCE: List each source as [Passage N] filename.pdf\n"
    "Answer using ONLY the provided document passages. "
    "Always cite both the passage number AND the actual filename together. "
    "If information is not in the passages say so clearly."
)

async def call_llm(api_key, user_prompt):
    if USE_OLLAMA:
        url   = OLLAMA_URL
        model = OLLAMA_MODEL
        headers = {"Content-Type": "application/json"}
    else:
        url   = GROQ_URL
        model = GROQ_MODEL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_prompt}
        ],
        "max_tokens": 1024,
        "temperature": 0.2
    }

    try:
        async with httpx.AsyncClient(timeout=None) as client:
            res = await client.post(url, headers=headers, json=payload)
        print(f"LLM status: {res.status_code}")
        print(f"LLM response: {res.text[:300]}")
    except httpx.ConnectError as e:
        print(f"ConnectError: {e}")
        if USE_OLLAMA:
            raise HTTPException(500, "Ollama is not running. Run: ollama serve")
        raise HTTPException(500, "Could not connect to LLM service")
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(500, f"LLM call failed: {str(e)}")

    if res.status_code in (401, 403):
        raise HTTPException(401, "Invalid API key")
    if res.status_code == 429:
        raise HTTPException(429, "Rate limit. Wait a moment and try again.")
    if res.status_code != 200:
        raise HTTPException(500, f"LLM error {res.status_code}: {res.text[:300]}")

    data = res.json()
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError):
        raise HTTPException(500, f"Unexpected response: {str(data)[:200]}")

@asynccontextmanager
async def lifespan(app):
    init_db()
    yield

app = FastAPI(title="DocQA", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/", response_class=HTMLResponse)
async def root():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")

@app.get("/api/documents")
async def list_documents():
    conn = get_db()
    rows = conn.execute("SELECT * FROM documents ORDER BY created_at DESC").fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    doc_id = str(uuid.uuid4())
    ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else 'txt'
    save_path = UPLOAD_DIR / f"{doc_id}.{ext}"
    content = await file.read()
    save_path.write_bytes(content)
    try:
        text = extract_text(save_path, file.filename)
    except Exception as e:
        save_path.unlink(missing_ok=True)
        raise HTTPException(400, str(e))
    if not text or len(text.strip()) < 20:
        save_path.unlink(missing_ok=True)
        raise HTTPException(400, "Could not extract meaningful text from file")
    chunks = chunk_text(text)
    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO documents (id, name, size, filetype, chunk_count) VALUES (?,?,?,?,?)",
            (doc_id, file.filename, len(content), ext, len(chunks))
        )
        for seq, chunk in enumerate(chunks):
            conn.execute(
                "INSERT INTO chunks (id, doc_id, seq, text, vector) VALUES (?,?,?,?,?)",
                (str(uuid.uuid4()), doc_id, seq, chunk, json.dumps(build_tf_vector(chunk)))
            )
        conn.commit()
    finally:
        conn.close()
    return {"id": doc_id, "name": file.filename, "chunk_count": len(chunks), "size": len(content)}

@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id):
    conn = get_db()
    if not conn.execute("SELECT id FROM documents WHERE id=?", (doc_id,)).fetchone():
        conn.close()
        raise HTTPException(404, "Document not found")
    conn.execute("DELETE FROM chunks WHERE doc_id=?", (doc_id,))
    conn.execute("DELETE FROM documents WHERE id=?", (doc_id,))
    conn.commit()
    conn.close()
    for p in UPLOAD_DIR.glob(f"{doc_id}.*"):
        p.unlink(missing_ok=True)
    return {"deleted": doc_id}

class QueryRequest(BaseModel):
    question: str
    api_key: str
    username: str = "Anonymous"

@app.post("/api/query")
async def query_documents(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(400, "Question cannot be empty")
    if not USE_OLLAMA and not req.api_key.strip():
        raise HTTPException(400, "API key required")

    conn = get_db()
    if conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0] == 0:
        conn.close()
        raise HTTPException(400, "No documents in database. Run bulk_import.py first.")
    all_chunks = conn.execute(
        "SELECT c.id, c.doc_id, c.text, c.vector, d.name as doc_name "
        "FROM chunks c JOIN documents d ON c.doc_id = d.id"
    ).fetchall()
    conn.close()

    query_vec = build_tf_vector(req.question)

    # Load positively rated queries to boost relevant chunks
    conn2 = get_db()
    good_questions = conn2.execute(
        "SELECT q.question FROM feedback f JOIN queries q ON f.query_id = q.id WHERE f.rating = 'up'"
    ).fetchall()
    conn2.close()
    good_vecs = [build_tf_vector(row['question']) for row in good_questions]

    scored = []
    for r in all_chunks:
        vec = json.loads(r['vector'])
        base_score = cosine_similarity(query_vec, vec)
        # Boost chunks that appeared in positively rated responses
        boost = max((cosine_similarity(gv, vec) * 0.15) for gv in good_vecs) if good_vecs else 0
        scored.append({**dict(r), 'score': base_score + boost})

    scored = sorted(scored, key=lambda x: x['score'], reverse=True)
    top_chunks = [c for c in scored[:TOP_K] if c['score'] > 0.005]

    if not top_chunks:
        return {
            "answer": "No relevant passages found. Try rephrasing your question.",
            "sources": [],
            "query_id": None
        }

    context = "\n\n---\n\n".join(
        f"[Passage {i+1}] Source: {c['doc_name']}\n{c['text']}"
        for i, c in enumerate(top_chunks)
    )
    user_prompt = f"Document passages:\n\n{context}\n\n---\n\nQuestion: {req.question}"
    answer = await call_llm(req.api_key, user_prompt)

    seen, sources = set(), []
    for c in top_chunks:
        if c['doc_id'] not in seen:
            seen.add(c['doc_id'])
            sources.append({
                "doc_id": c['doc_id'],
                "name": c['doc_name'],
                "score": round(c['score'], 4)
            })

    query_id = str(uuid.uuid4())
    conn = get_db()
    conn.execute(
        "INSERT INTO queries (id, question, answer, sources, username) VALUES (?,?,?,?,?)",
        (query_id, req.question, answer, json.dumps(sources), req.username)
    )
    conn.commit()
    conn.close()
    return {"answer": answer, "sources": sources, "query_id": query_id}

@app.get("/admin", response_class=HTMLResponse)
async def admin_page():
    return (BASE_DIR / "static" / "admin.html").read_text(encoding="utf-8")

@app.get("/api/admin/feedback")
async def admin_feedback():
    conn = get_db()
    rows = conn.execute("""
        SELECT f.id, f.rating, f.comment, f.created_at,
               f.username, q.question
        FROM feedback f
        LEFT JOIN queries q ON f.query_id = q.id
        ORDER BY f.created_at DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.get("/api/history")
async def query_history(limit: int = 20):
    conn = get_db()
    rows = conn.execute(
        "SELECT * FROM queries ORDER BY created_at DESC LIMIT ?", (limit,)
    ).fetchall()
    conn.close()
    result = []
    for r in rows:
        row = dict(r)
        row['sources'] = json.loads(row['sources'] or '[]')
        result.append(row)
    return result

class FeedbackRequest(BaseModel):
    query_id: str
    rating: str = None
    comment: str = None
    username: str = "Anonymous"

@app.post("/api/feedback")
async def save_feedback(req: FeedbackRequest):
    conn = get_db()
    import uuid as _uuid
    conn.execute(
        "INSERT INTO feedback (id, query_id, rating, comment, username) VALUES (?,?,?,?,?)",
        (str(_uuid.uuid4()), req.query_id, req.rating, req.comment, req.username)
    )
    conn.commit()
    conn.close()
    return {"saved": True}

# ── Confidential detection ───────────────────────────────────────
import re as _re

CONFIDENTIAL_PATTERNS = [
    r'\b(confidential|classified|secret|restricted|internal only)\b',
    r'\b(ssn|social security|aadhar|pan card|passport number)\b',
    r'\b(password|api.?key|token|secret.?key)\b',
    r'\b(salary|bank account|credit card|cvv)\b',
    r'\b(medical record|patient id|diagnosis|prescription)\b',
    r'\b(do not distribute|proprietary|not for distribution)\b',
    r'\d{3}-\d{2}-\d{4}',
    r'\b\d{16}\b',
]

def is_confidential(text):
    found = []
    for pat in CONFIDENTIAL_PATTERNS:
        matches = _re.findall(pat, text.lower(), _re.IGNORECASE)
        if matches:
            found.extend(matches[:2])
    return len(found) > 0, list(set(found))[:5]

# ── Masking rules ────────────────────────────────────────────────
MASK_RULES = [
    # Emails
    (r'[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}', '[EMAIL REDACTED]'),
    # Phone numbers (various formats)
    (r'(\+?\d[\d\s\-\(\)]{8,}\d)', '[PHONE REDACTED]'),
    # SSN
    (r'\d{3}[-\s]\d{2}[-\s]\d{4}', '[SSN REDACTED]'),
    # Credit/debit card numbers
    (r'(?:\d{4}[-\s]?){3}\d{4}', '[CARD REDACTED]'),
    # Aadhar (12 digit Indian ID)
    (r'\d{4}\s\d{4}\s\d{4}', '[AADHAR REDACTED]'),
    # PAN card (Indian)
    (r'[A-Z]{5}\d{4}[A-Z]', '[PAN REDACTED]'),
    # Passport numbers
    (r'[A-Z]{1,2}\d{6,7}', '[PASSPORT REDACTED]'),
    # IP addresses
    (r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}', '[IP REDACTED]'),
    # API keys / tokens (long alphanumeric strings after key= or token=)
    (r'(api[_\s]?key|token|secret|password|passwd|pwd)\s*[=:]\s*\S+', r': [REDACTED]'),
    # Salary / financial amounts
    (r'(salary|ctc|package|compensation|stipend)\s*[=:of]?\s*[\$₹£€]?\s*[\d,]+', r': [AMOUNT REDACTED]'),
    # Bank account numbers (8-18 digits)
    (r'\d{8,18}', '[ACCOUNT REDACTED]'),
]

def mask_text(text: str) -> tuple[str, list, int]:
    """Returns (masked_text, list_of_what_was_masked, count_of_replacements)"""
    import re as _r
    masked = text
    found = []
    total = 0
    for pattern, replacement in MASK_RULES:
        matches = _r.findall(pattern, masked, _r.IGNORECASE)
        if matches:
            for m in matches[:3]:
                term = m if isinstance(m, str) else m[0]
                found.append(term[:40])
            count = len(_r.findall(pattern, masked, _r.IGNORECASE))
            total += count
            masked = _r.sub(pattern, replacement, masked, flags=_r.IGNORECASE)
    return masked, list(set(found))[:8], total


def extract_file_text(content_bytes: bytes, filename: str) -> str:
    ext = filename.rsplit('.', 1)[-1].lower()
    if ext == 'txt':
        return content_bytes.decode('utf-8', errors='replace')
    if ext == 'pdf':
        if not HAS_PDF:
            raise HTTPException(400, "PyPDF2 not installed")
        reader = PyPDF2.PdfReader(io.BytesIO(content_bytes))
        return '\n'.join(page.extract_text() or '' for page in reader.pages)
    if ext in ('docx', 'doc'):
        if not HAS_DOCX:
            raise HTTPException(400, "python-docx not installed")
        doc = DocxDocument(io.BytesIO(content_bytes))
        return '\n'.join(p.text for p in doc.paragraphs)
    raise HTTPException(400, f"Unsupported: .{ext}")


@app.post("/api/check-confidential")
async def check_confidential_file(file: UploadFile = File(...)):
    content_bytes = await file.read()
    try:
        text = extract_file_text(content_bytes, file.filename)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read file: {str(e)}")

    flagged, found_terms = is_confidential(text)
    masked_text, masked_terms, mask_count = mask_text(text)

    return {
        "filename": file.filename,
        "flagged": flagged,
        "found_terms": found_terms,
        "masked_count": mask_count,
        "masked_terms": masked_terms,
        "masked_text_preview": masked_text[:500],
        "message": (
            f"CONFIDENTIAL CONTENT DETECTED — {mask_count} sensitive item(s) masked. "
            "Data has been redacted and will NOT be leaked to the AI."
            if flagged else
            "No confidential content detected. Safe to index."
        ),
        "safe_to_index": True,  # always safe after masking
        "word_count": len(text.split()),
        "masked_word_count": len(masked_text.split())
    }


@app.post("/api/index-masked")
async def index_masked_file(file: UploadFile = File(...)):
    """Extract text, mask confidential data, then index the masked version."""
    content_bytes = await file.read()
    try:
        raw_text = extract_file_text(content_bytes, file.filename)
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read file: {str(e)}")

    # Mask confidential content before indexing
    masked_text, masked_terms, mask_count = mask_text(raw_text)

    # Index the masked text (not the original)
    doc_name = file.filename
    if mask_count > 0:
        doc_name = f"[MASKED] {file.filename}"

    chunks = chunk_text(masked_text)
    doc_id = str(uuid.uuid4())

    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO documents (id, name, size, filetype, chunk_count) VALUES (?,?,?,?,?)",
            (doc_id, doc_name, len(content_bytes), file.filename.rsplit('.',1)[-1].lower(), len(chunks))
        )
        for seq, chunk in enumerate(chunks):
            conn.execute(
                "INSERT INTO chunks (id, doc_id, seq, text, vector) VALUES (?,?,?,?,?)",
                (str(uuid.uuid4()), doc_id, seq, chunk, json.dumps(build_tf_vector(chunk)))
            )
        conn.commit()
    finally:
        conn.close()

    return {
        "id": doc_id,
        "name": doc_name,
        "chunk_count": len(chunks),
        "mask_count": mask_count,
        "masked_terms": masked_terms,
        "message": f"Indexed with {mask_count} sensitive item(s) masked." if mask_count > 0 else "Indexed successfully."
    }

# ── PDF Generation ────────────────────────────────────────────────
class PDFRequest(BaseModel):
    topic: str
    api_key: str
    groq_key: str = ""
    username: str = "Anonymous"

@app.post("/api/generate-pdf")
async def generate_pdf(req: PDFRequest):
    if not req.topic.strip():
        raise HTTPException(400, "Topic cannot be empty")
    if not req.groq_key.strip():
        raise HTTPException(400, "Groq API key required for PDF generation")

    prompt = f"""You are a technical writer. Write a complete detailed guide about: {req.topic}

You MUST follow this EXACT format. Do NOT skip any section. Write full paragraphs for every section.

TITLE: {req.topic}

INTRODUCTION:
[Write 3 full paragraphs here introducing the topic, its importance, and what the reader will learn]

TABLE OF CONTENTS:
1. What is {req.topic}
2. Prerequisites and Requirements
3. Step by Step Installation Guide
4. Configuration and Setup
5. Troubleshooting Common Issues

SECTION 1: What is {req.topic}
[Write 3 full paragraphs explaining what this is, its history, and why it matters]

SECTION 2: Prerequisites and Requirements
[Write 3 full paragraphs about hardware requirements, software requirements, and what you need before starting]

SECTION 3: Step by Step Installation Guide
[Write 4 full paragraphs with detailed step by step instructions for the complete process]

SECTION 4: Configuration and Setup
[Write 3 full paragraphs about how to configure and set up after installation]

SECTION 5: Troubleshooting Common Issues
[Write 3 full paragraphs covering common problems and their solutions]

CONCLUSION:
[Write 2 full paragraphs summarizing what was covered and next steps]

IMPORTANT: Write actual detailed content in every section. Do not use placeholder text. Be thorough and specific about {req.topic}."""

    # Always use Groq for PDF generation (fast + free)
    import httpx as _httpx
    try:
        async with _httpx.AsyncClient(timeout=60) as client:
            res = await client.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {req.groq_key}", "Content-Type": "application/json"},
                json={"model": "llama-3.3-70b-versatile", "messages": [{"role": "user", "content": prompt}], "max_tokens": 6000, "temperature": 0.3}
            )
        if res.status_code in (401, 403):
            raise HTTPException(401, "Invalid Groq API key")
        if res.status_code == 429:
            raise HTTPException(429, "Groq rate limit. Wait a moment.")
        if res.status_code != 200:
            raise HTTPException(500, f"Groq error: {res.text[:200]}")
        answer = res.json()["choices"][0]["message"]["content"]
    except _httpx.ConnectError:
        raise HTTPException(500, "Could not connect to Groq API")

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.lib.units import cm, inch
        from reportlab.lib.colors import HexColor
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, HRFlowable
        from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
            leftMargin=2.2*cm, rightMargin=2.2*cm,
            topMargin=2*cm, bottomMargin=2*cm)

        navy   = HexColor('#1a3a6b')
        orange = HexColor('#f47920')
        dkgray = HexColor('#3a4a5c')
        ltgray = HexColor('#6b7a8d')

        sTitle = ParagraphStyle('T', fontSize=26, fontName='Helvetica-Bold',
            textColor=navy, spaceAfter=8, alignment=TA_CENTER, leading=32)
        sSub   = ParagraphStyle('S', fontSize=11, fontName='Helvetica',
            textColor=ltgray, spaceAfter=6, alignment=TA_CENTER)
        sH1    = ParagraphStyle('H1', fontSize=15, fontName='Helvetica-Bold',
            textColor=navy, spaceBefore=18, spaceAfter=8)
        sH2    = ParagraphStyle('H2', fontSize=12, fontName='Helvetica-Bold',
            textColor=orange, spaceBefore=14, spaceAfter=6)
        sBody  = ParagraphStyle('B', fontSize=10.5, fontName='Helvetica',
            textColor=dkgray, spaceAfter=8, leading=17, alignment=TA_JUSTIFY)
        sTOC   = ParagraphStyle('TC', fontSize=11.5, fontName='Helvetica',
            textColor=navy, spaceAfter=7, leftIndent=24)

        story = []

        # ── Robust parser ───────────────────────────────────────────
        import re as re2
        lines = answer.strip().split('\n')
        title = req.topic
        toc_items = []
        ordered_sections = []   # list of (key, text)
        current_key = None
        current_buf = []
        mode = None

        def flush():
            nonlocal current_key, current_buf
            if current_key and current_buf:
                ordered_sections.append((current_key, ' '.join(current_buf)))
            current_key = None
            current_buf = []

        for line in lines:
            ls = line.strip()
            if not ls:
                continue
            if ls.upper().startswith('TITLE:'):
                title = ls.split(':', 1)[1].strip()
            elif re2.match(r'TABLE OF CONTENTS\s*:?', ls, re2.IGNORECASE):
                flush(); mode = 'toc'
            elif re2.match(r'INTRODUCTION\s*:?', ls, re2.IGNORECASE):
                flush(); current_key = 'INTRODUCTION'; current_buf = []; mode = 'section'
            elif re2.match(r'CONCLUSION\s*:?', ls, re2.IGNORECASE):
                flush(); current_key = 'CONCLUSION'; current_buf = []; mode = 'section'
            elif re2.match(r'SECTION\s+\d+\s*:', ls, re2.IGNORECASE):
                flush()
                sec_title = ls.split(':', 1)[1].strip() if ':' in ls else ls
                current_key = sec_title; current_buf = []; mode = 'section'
            elif mode == 'toc' and ls and (ls[0].isdigit() or ls.startswith('-') or ls.startswith('*')):
                clean = re2.sub(r'^[\d\-\*\.\s]+', '', ls).strip()
                if clean:
                    toc_items.append(clean)
            elif mode == 'section' and ls:
                # skip lines that look like new headers
                if not re2.match(r'^(SECTION|TABLE|TITLE|INTRODUCTION|CONCLUSION)\s*[\d:]', ls, re2.IGNORECASE):
                    current_buf.append(ls)

        flush()

        # fallback: if no sections parsed, split raw answer into chunks
        if not ordered_sections:
            chunks = [p.strip() for p in answer.split('\n\n') if p.strip()]
            if chunks:
                ordered_sections.append(('INTRODUCTION', chunks[0]))
                for i, chunk in enumerate(chunks[1:-1], 1):
                    ordered_sections.append((f'Section {i}', chunk))
                if len(chunks) > 1:
                    ordered_sections.append(('CONCLUSION', chunks[-1]))

        if not toc_items:
            toc_items = [k for k, _ in ordered_sections if k not in ('INTRODUCTION', 'CONCLUSION')]

        def clean(text):
            # Remove markdown formatting
            t = re2.sub(r'\*\*(.*?)\*\*', r'\1', text)
            t = re2.sub(r'\*(.*?)\*', r'\1', t)
            t = re2.sub(r'^#+\s+', '', t, flags=re2.MULTILINE)
            # Remove lines that look like duplicate headers
            t = re2.sub(r'^(TITLE|TABLE OF CONTENTS|SECTION \d+|INTRODUCTION|CONCLUSION).*$', '', t, flags=re2.MULTILINE|re2.IGNORECASE)
            return t.strip()

        def write_section_text(text):
            text = clean(text)
            parts = re2.split(r'(?<=[.!?])\s{2,}|\n', text)
            buf2 = ''
            for part in parts:
                part = part.strip()
                if not part:
                    continue
                buf2 += part + ' '
                if len(buf2) > 600:
                    story.append(Paragraph(buf2.strip(), sBody))
                    buf2 = ''
            if buf2.strip():
                story.append(Paragraph(buf2.strip(), sBody))

        # ── COVER PAGE ───────────────────────────────────────────────
        story.append(Spacer(1, 1.2*inch))
        story.append(Paragraph(title.upper(), sTitle))
        story.append(Spacer(1, 0.15*inch))
        story.append(HRFlowable(width="100%", thickness=3, color=orange))
        story.append(Spacer(1, 0.05*inch))
        story.append(HRFlowable(width="100%", thickness=1, color=navy))
        story.append(Spacer(1, 0.3*inch))
        story.append(Paragraph("Generated by NEXUS Document Intelligence System", sSub))
        story.append(Paragraph(f"Prepared for: {req.username}", sSub))
        story.append(PageBreak())

        # ── TABLE OF CONTENTS ────────────────────────────────────────
        from reportlab.platypus.tableofcontents import TableOfContents
        sTOCLine = ParagraphStyle('tl', fontSize=11, fontName='Helvetica',
            textColor=navy, spaceAfter=7, leftIndent=0, leading=16)

        toc = TableOfContents()
        toc.levelStyles = [sTOCLine]
        toc.dotsMinLevel = 0

        story.append(Paragraph("TABLE OF CONTENTS", sH1))
        story.append(HRFlowable(width="100%", thickness=1.5, color=orange))
        story.append(Spacer(1, 0.2*inch))
        story.append(toc)
        story.append(PageBreak())

        # ── ALL SECTIONS with TOC bookmarks ─────────────────────────
        class TocHeading(Paragraph):
            """Paragraph that notifies TOC of its page number."""
            def __init__(self, text, style, toc, level=0):
                super().__init__(text, style)
                self._toc = toc
                self._level = level
                self._label = text

            def draw(self):
                super().draw()
                self._toc.notify('TOCEntry', (self._level, self._label, self.canv.getPageNumber()))

        sec_num = 0
        for key, text in ordered_sections:
            if key == 'INTRODUCTION':
                label = 'INTRODUCTION'
                story.append(TocHeading(label, sH1, toc, 0))
                story.append(HRFlowable(width="100%", thickness=1.5, color=navy))
            elif key == 'CONCLUSION':
                label = 'CONCLUSION'
                story.append(TocHeading(label, sH1, toc, 0))
                story.append(HRFlowable(width="100%", thickness=1.5, color=navy))
            else:
                sec_num += 1
                label = f"{sec_num}. {key.upper()}"
                story.append(TocHeading(label, sH2, toc, 0))
                story.append(HRFlowable(width="100%", thickness=1, color=orange))
            story.append(Spacer(1, 0.08*inch))
            write_section_text(text)
            story.append(Spacer(1, 0.12*inch))

        # Page number footer
        from reportlab.lib.units import cm
        from reportlab.platypus import Frame, PageTemplate
        from reportlab.lib.colors import HexColor as HC

        def on_page(canvas, doc_obj):
            canvas.saveState()
            # Skip cover page (page 1)
            if doc_obj.page > 1:
                # Bottom line
                canvas.setStrokeColor(HC('#1a3a6b'))
                canvas.setLineWidth(0.5)
                canvas.line(2.2*cm, 1.5*cm, A4[0]-2.2*cm, 1.5*cm)
                # Page number
                canvas.setFont('Helvetica', 8)
                canvas.setFillColor(HC('#6b7a8d'))
                canvas.drawCentredString(A4[0]/2, 1.1*cm, f'Page {doc_obj.page}')
                # Title in footer
                canvas.setFont('Helvetica', 7)
                canvas.drawString(2.2*cm, 1.1*cm, title[:60])
                # Right side: NEXUS
                canvas.drawRightString(A4[0]-2.2*cm, 1.1*cm, 'NEXUS DIS')
            canvas.restoreState()

        doc.multiBuild(story, onFirstPage=on_page, onLaterPages=on_page)
        buf.seek(0)

        safe = re2.sub(r'[^a-z0-9_]', '_', title.lower())[:40]
        return StreamingResponse(buf, media_type='application/pdf',
            headers={'Content-Disposition': f'attachment; filename="nexus_{safe}.pdf"'})

    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(500, f"PDF generation error: {str(e)}")

@app.get("/api/stats")
async def get_stats():
    conn = get_db()
    d = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    c = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    q = conn.execute("SELECT COUNT(*) FROM queries").fetchone()[0]
    conn.close()
    return {"documents": d, "chunks": c, "queries": q}
