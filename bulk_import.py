"""
Bulk Import Script for DocQA
Drop all your PDF, DOCX, TXT files into a folder and run this script.
It will automatically index all of them into your database.
"""
import json, math, re, sqlite3, uuid, sys, time
from pathlib import Path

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

# ── Config ────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).parent
DB_PATH       = BASE_DIR / "docqa.sqlite"
UPLOAD_DIR    = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
CHUNK_SIZE    = 500
CHUNK_OVERLAP = 80
SUPPORTED     = {'.pdf', '.docx', '.doc', '.txt'}

# ── Database ──────────────────────────────────────────────────────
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
            created_at TEXT DEFAULT (datetime('now'))
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
    """)
    conn.commit()
    conn.close()

# ── TF-IDF ────────────────────────────────────────────────────────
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

def chunk_text(text):
    words = text.split()
    chunks, i = [], 0
    while i < len(words):
        chunk = ' '.join(words[i:i + CHUNK_SIZE])
        if chunk.strip():
            chunks.append(chunk)
        i += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

# ── Text extraction ───────────────────────────────────────────────
def extract_text(path):
    ext = path.suffix.lower()
    if ext == '.txt':
        return path.read_text(errors='replace')
    if ext == '.pdf':
        if not HAS_PDF:
            raise Exception("PyPDF2 not installed. Run: pip install PyPDF2")
        text = []
        with open(path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            for page in reader.pages:
                text.append(page.extract_text() or '')
        return '\n'.join(text)
    if ext in ('.docx', '.doc'):
        if not HAS_DOCX:
            raise Exception("python-docx not installed. Run: pip install python-docx")
        doc = DocxDocument(path)
        return '\n'.join(p.text for p in doc.paragraphs)
    raise Exception(f"Unsupported file type: {ext}")

# ── Check already imported ────────────────────────────────────────
def already_imported(name):
    conn = get_db()
    row = conn.execute("SELECT id FROM documents WHERE name=?", (name,)).fetchone()
    conn.close()
    return row is not None

# ── Import single file ────────────────────────────────────────────
def import_file(path):
    if already_imported(path.name):
        print(f"  ⏭  SKIP     {path.name} (already imported)")
        return 'skipped'

    try:
        text = extract_text(path)
    except Exception as e:
        print(f"  ✗  ERROR    {path.name} — {e}")
        return 'error'

    if not text or len(text.strip()) < 20:
        print(f"  ✗  EMPTY    {path.name} — no text extracted")
        return 'error'

    chunks = chunk_text(text)
    doc_id = str(uuid.uuid4())
    ext = path.suffix.lower().lstrip('.')

    # Copy file to uploads folder
    dest = UPLOAD_DIR / f"{doc_id}{path.suffix}"
    dest.write_bytes(path.read_bytes())

    conn = get_db()
    try:
        conn.execute(
            "INSERT INTO documents (id, name, size, filetype, chunk_count) VALUES (?,?,?,?,?)",
            (doc_id, path.name, path.stat().st_size, ext, len(chunks))
        )
        for seq, chunk in enumerate(chunks):
            conn.execute(
                "INSERT INTO chunks (id, doc_id, seq, text, vector) VALUES (?,?,?,?,?)",
                (str(uuid.uuid4()), doc_id, seq, chunk, json.dumps(build_tf_vector(chunk)))
            )
        conn.commit()
        print(f"  ✓  IMPORTED {path.name} — {len(chunks)} chunks")
        return 'imported'
    except Exception as e:
        conn.rollback()
        print(f"  ✗  DB ERROR {path.name} — {e}")
        return 'error'
    finally:
        conn.close()

# ── Main ──────────────────────────────────────────────────────────
def main():
    init_db()

    # Get folder from command line or ask user
    if len(sys.argv) > 1:
        folder = Path(sys.argv[1])
    else:
        print("\n" + "="*55)
        print("  DocQA — Bulk Import Tool")
        print("="*55)
        folder_input = input("\n  Enter the full path to your documents folder:\n  > ").strip().strip('"')
        folder = Path(folder_input)

    if not folder.exists():
        print(f"\n  ERROR: Folder not found: {folder}")
        sys.exit(1)

    # Find all supported files (including subfolders)
    files = [f for f in folder.rglob('*') if f.suffix.lower() in SUPPORTED and f.is_file()]

    if not files:
        print(f"\n  No PDF, DOCX, or TXT files found in: {folder}")
        sys.exit(1)

    print(f"\n  Found {len(files)} files in: {folder}")
    print(f"  Starting import...\n")

    start = time.time()
    counts = {'imported': 0, 'skipped': 0, 'error': 0}

    for i, f in enumerate(files, 1):
        print(f"  [{i}/{len(files)}] ", end='')
        result = import_file(f)
        counts[result] += 1

    elapsed = round(time.time() - start, 1)

    print("\n" + "="*55)
    print(f"  DONE in {elapsed}s")
    print(f"  ✓ Imported : {counts['imported']} files")
    print(f"  ⏭ Skipped  : {counts['skipped']} files (already in DB)")
    print(f"  ✗ Errors   : {counts['error']} files")
    print("="*55)
    print("\n  Open http://localhost:8000 and start asking questions!\n")

if __name__ == '__main__':
    main()
