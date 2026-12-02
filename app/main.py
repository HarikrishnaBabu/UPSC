import datetime as dt
import hashlib
import io
import json
import os
import re
import sqlite3
from pathlib import Path

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

load_dotenv()
BASE = Path(__file__).resolve().parent
DB_PATH = os.getenv("DB_PATH", str(BASE.parent / "data" / "notes.db"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
PROVIDER = os.getenv("AI_PROVIDER", "ollama").lower()  # ollama | gemini
MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")
GEMINI_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OCR_LANG = os.getenv("OCR_LANG", "eng")
INTERVALS = [1, 3, 7, 16, 35]  # spaced repetition (days)

SUBJECTS = [
    ("Indian History", "GS I"), ("Ancient History", "GS I"), ("Medieval History", "GS I"),
    ("Modern History", "GS I"), ("Indian Culture", "GS I"), ("Geography", "GS I"),
    ("Indian Society", "GS I"), ("World History", "GS I"),
    ("Indian Polity", "GS II"), ("Constitution", "GS II"), ("Governance", "GS II"),
    ("Social Justice", "GS II"), ("International Relations", "GS II"),
    ("Indian Economy", "GS III"), ("Agriculture", "GS III"), ("Science and Technology", "GS III"),
    ("Environment and Ecology", "GS III"), ("Biodiversity", "GS III"),
    ("Disaster Management", "GS III"), ("Internal Security", "GS III"),
    ("Ethics", "GS IV"), ("Integrity", "GS IV"), ("Aptitude", "GS IV"),
    ("Emotional Intelligence", "GS IV"), ("Case Studies", "GS IV"),
    ("Current Affairs", ""), ("Government Schemes", ""), ("Important Reports and Indexes", ""),
    ("Important Personalities", ""), ("Tamil Nadu Current Affairs", ""),
    ("Essay Preparation", ""), ("Prelims Facts", ""),
]
SUBJECT_NAMES = [s for s, _ in SUBJECTS]
SECTIONS = ["summary", "why_in_news", "background", "key_facts", "upsc_relevance", "prelims",
            "mains", "advantages_challenges", "government_initiatives", "way_forward", "keywords"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS notes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, newspaper TEXT DEFAULT '',
  pub_date TEXT DEFAULT '', url TEXT DEFAULT '', subject TEXT NOT NULL, subtopic TEXT NOT NULL,
  gs_paper TEXT DEFAULT '', category TEXT DEFAULT 'Both', syllabus TEXT DEFAULT '',
  content TEXT DEFAULT '{}', tags TEXT DEFAULT '', personal TEXT DEFAULT '',
  is_read INTEGER DEFAULT 0, important INTEGER DEFAULT 0, bookmarked INTEGER DEFAULT 0,
  in_revision INTEGER DEFAULT 0, rev_stage INTEGER DEFAULT 0, next_review TEXT DEFAULT '',
  last_revised TEXT DEFAULT '', dup_hash TEXT UNIQUE, created_at TEXT, updated_at TEXT);
"""


def db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


with db() as _c:
    _c.executescript(SCHEMA)

app = FastAPI(title="UPSC Smart Notes")


class NoteIn(BaseModel):
    title: str
    newspaper: str = ""
    pub_date: str = ""
    url: str = ""
    subject: str
    subtopic: str
    gs_paper: str = ""
    category: str = "Both"
    syllabus: str = ""
    content: dict = {}
    tags: str = ""
    personal: str = ""


class GenIn(BaseModel):
    text: str
    newspaper: str = ""
    pub_date: str = ""
    headline: str = ""
    url: str = ""
    subject: str = ""


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def today():
    return dt.date.today().isoformat()


def dup_hash(n: NoteIn):
    key = re.sub(r"\W+", "", n.title.lower()) + "|" + n.pub_date
    return hashlib.sha1(key.encode()).hexdigest()


def row(r):
    d = dict(r)
    d["content"] = json.loads(d["content"] or "{}")
    d.pop("dup_hash", None)
    return d


def validate(n: NoteIn):
    if not n.title.strip():
        raise HTTPException(400, "Headline/title is required.")
    if n.subject not in SUBJECT_NAMES:
        raise HTTPException(400, "Please select a valid UPSC subject.")
    if not n.subtopic.strip():
        raise HTTPException(400, "Please enter a subtopic.")


# ---------------- AI ----------------
PROMPT = """You are a UPSC Civil Services exam mentor. Read the text below (it may contain several
newspaper articles, OCR noise and advertisements). Ignore advertisements. For EACH distinct news
article return concise UPSC notes. RULES: use only facts present in the text; never invent facts,
numbers or dates; if text is unreadable write "[unclear]"; be brief (bullets separated by newline).
Return ONLY JSON: {{"articles":[{{
"headline":"", "newspaper_relevance":"high|medium|low", "subject":"one of: {subjects}",
"subtopic":"", "gs_paper":"GS I|GS II|GS III|GS IV|", "category":"Prelims|Mains|Both",
"syllabus":"relevant syllabus topic",
"summary":"3-5 simple sentences", "why_in_news":"", "background":"", "key_facts":"",
"upsc_relevance":"", "prelims":"", "mains":"", "advantages_challenges":"",
"government_initiatives":"", "way_forward":"", "keywords":"comma separated"}}]}}
Use "" for a section if not applicable. {hint}
TEXT:
{text}"""


def call_gemini(prompt: str) -> str:
    if not GEMINI_KEY:
        raise HTTPException(500, "GEMINI_API_KEY is not set. Add it to .env or as a Codespaces secret.")
    try:
        r = httpx.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent",
            params={"key": GEMINI_KEY}, timeout=120,
            json={"contents": [{"parts": [{"text": prompt}]}],
                  "generationConfig": {"temperature": 0.2, "responseMimeType": "application/json"}})
    except httpx.HTTPError as e:
        raise HTTPException(502, f"Could not reach Gemini: {e}")
    if r.status_code != 200:
        raise HTTPException(502, f"Gemini error {r.status_code}: {r.text[:200]}")
    try:
        return r.json()["candidates"][0]["content"]["parts"][0]["text"]
    except Exception:
        raise HTTPException(502, "Gemini returned no answer (the text may have been blocked). Try again.")


def call_ai(prompt: str) -> str:
    return call_gemini(prompt) if PROVIDER == "gemini" else call_ollama(prompt)


def call_ollama(prompt: str) -> str:
    try:
        r = httpx.post(f"{OLLAMA_URL}/api/generate", timeout=600, json={
            "model": MODEL, "prompt": prompt, "stream": False, "format": "json",
            "options": {"temperature": 0.2, "num_ctx": 8192}})
    except httpx.ConnectError:
        raise HTTPException(502, f"Cannot reach Ollama at {OLLAMA_URL}. Start it with `ollama serve`.")
    except httpx.TimeoutException:
        raise HTTPException(504, "The AI model took too long. Try a shorter text or a smaller model.")
    if r.status_code != 200:
        raise HTTPException(502, f"Ollama error: {r.text[:200]} (is model '{MODEL}' pulled?)")
    return r.json().get("response", "")


def as_text(v):
    if isinstance(v, list):
        return "\n".join("• " + str(x).lstrip("•- ") for x in v)
    return str(v or "").strip()


def normalize(a: dict, req: GenIn):
    subject = a.get("subject") if a.get("subject") in SUBJECT_NAMES else (req.subject or "Current Affairs")
    if req.subject in SUBJECT_NAMES:
        subject = req.subject
    gs = dict(SUBJECTS).get(subject, "") or str(a.get("gs_paper", ""))
    gs = gs if gs in ("GS I", "GS II", "GS III", "GS IV") else ""
    cat = a.get("category") if a.get("category") in ("Prelims", "Mains", "Both") else "Both"
    rel = str(a.get("newspaper_relevance", "medium")).lower()
    return {
        "title": req.headline or as_text(a.get("headline")) or "Untitled",
        "newspaper": req.newspaper, "pub_date": req.pub_date, "url": req.url,
        "subject": subject, "subtopic": as_text(a.get("subtopic")) or subject,
        "gs_paper": gs, "category": cat, "syllabus": as_text(a.get("syllabus")),
        "content": {k: as_text(a.get(k)) for k in SECTIONS},
        "tags": as_text(a.get("keywords")).replace("\n", ",").replace("•", "").strip(" ,"),
        "personal": "", "low_relevance": rel == "low",
    }


@app.post("/api/generate")
def generate(req: GenIn):
    text = req.text.strip()
    if len(text) < 40:
        raise HTTPException(400, "Please provide more article text (at least a few sentences).")
    hint = f"The user says this belongs to subject: {req.subject}." if req.subject else ""
    raw = call_ai(PROMPT.format(subjects=", ".join(SUBJECT_NAMES), hint=hint, text=text[:12000]))
    try:
        data = json.loads(raw)
        arts = data.get("articles") if isinstance(data, dict) else data
        if isinstance(data, dict) and not arts and "summary" in data:
            arts = [data]
        arts = [a for a in arts if isinstance(a, dict)]
    except Exception:
        raise HTTPException(502, "The AI returned an unreadable answer. Please try again.")
    if not arts:
        raise HTTPException(502, "The AI found no article in the text. Check the text and retry.")
    single = len(arts) == 1
    out = []
    for a in arts[:8]:
        r = GenIn(**{**req.model_dump(), "headline": req.headline if single else ""})
        out.append(normalize(a, r))
    return {"notes": out}


def ocr_image(img):
    import pytesseract
    from PIL import ImageOps
    img = ImageOps.autocontrast(ImageOps.grayscale(img))
    try:
        return pytesseract.image_to_string(img, lang=OCR_LANG)
    except pytesseract.TesseractNotFoundError:
        raise HTTPException(500, "Tesseract OCR is not installed. See README for installation.")


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    name = (file.filename or "").lower()
    data = await file.read()
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(400, "File too large (max 25 MB).")
    if not name.endswith((".jpg", ".jpeg", ".png", ".pdf")):
        raise HTTPException(400, "Unsupported file. Use JPG, JPEG, PNG or PDF.")
    from PIL import Image
    texts, pages = [], 1
    try:
        if name.endswith(".pdf"):
            import fitz
            doc = fitz.open(stream=data, filetype="pdf")
            pages = min(len(doc), 15)
            for p in list(doc)[:pages]:
                t = p.get_text().strip()
                if len(t) < 40:  # scanned page -> OCR
                    pix = p.get_pixmap(dpi=200)
                    t = ocr_image(Image.open(io.BytesIO(pix.tobytes("png"))))
                texts.append(t)
        else:
            texts.append(ocr_image(Image.open(io.BytesIO(data))))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(400, f"Could not read the file: {e}")
    text = "\n\n".join(t.strip() for t in texts).strip()
    if len(text) < 20:
        raise HTTPException(422, "No readable text found. Try a clearer, higher-resolution image.")
    return {"text": text, "pages": pages, "warning": "OCR can make mistakes - verify the text before generating."}


@app.get("/api/health")
def health():
    ocr = None
    try:
        import pytesseract
        ocr = pytesseract.get_tesseract_version().vstring
    except Exception:
        pass
    if PROVIDER == "gemini":
        return {"ollama": bool(GEMINI_KEY), "message": "Gemini key set" if GEMINI_KEY else "GEMINI_API_KEY missing",
                "model": GEMINI_MODEL, "models": [], "tesseract": ocr}
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        ok, msg = True, ("Model ready" if any(MODEL.split(":")[0] in m for m in models)
                         else f"Model '{MODEL}' not pulled. Run: ollama pull {MODEL}")
    except Exception:
        models, ok, msg = [], False, "Ollama is not running."
    return {"ollama": ok, "message": msg, "model": MODEL, "models": models, "tesseract": ocr}


@app.get("/api/taxonomy")
def taxonomy():
    return {"subjects": [{"name": s, "gs": g} for s, g in SUBJECTS], "sections": SECTIONS}


# ---------------- Notes ----------------
@app.post("/api/notes")
def create_note(n: NoteIn):
    validate(n)
    try:
        with db() as c:
            cur = c.execute(
                """INSERT INTO notes (title,newspaper,pub_date,url,subject,subtopic,gs_paper,category,
                syllabus,content,tags,personal,dup_hash,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (n.title, n.newspaper, n.pub_date, n.url, n.subject, n.subtopic, n.gs_paper, n.category,
                 n.syllabus, json.dumps(n.content), n.tags, n.personal, dup_hash(n), now(), now()))
            return row(c.execute("SELECT * FROM notes WHERE id=?", (cur.lastrowid,)).fetchone())
    except sqlite3.IntegrityError:
        raise HTTPException(409, "A note with this headline and date already exists.")


@app.put("/api/notes/{nid}")
def update_note(nid: int, n: NoteIn):
    validate(n)
    with db() as c:
        try:
            cur = c.execute(
                """UPDATE notes SET title=?,newspaper=?,pub_date=?,url=?,subject=?,subtopic=?,gs_paper=?,
                category=?,syllabus=?,content=?,tags=?,personal=?,dup_hash=?,updated_at=? WHERE id=?""",
                (n.title, n.newspaper, n.pub_date, n.url, n.subject, n.subtopic, n.gs_paper, n.category,
                 n.syllabus, json.dumps(n.content), n.tags, n.personal, dup_hash(n), now(), nid))
        except sqlite3.IntegrityError:
            raise HTTPException(409, "Another note already has this headline and date.")
        if not cur.rowcount:
            raise HTTPException(404, "Note not found.")
        return row(c.execute("SELECT * FROM notes WHERE id=?", (nid,)).fetchone())


@app.delete("/api/notes/{nid}")
def delete_note(nid: int):
    with db() as c:
        if not c.execute("DELETE FROM notes WHERE id=?", (nid,)).rowcount:
            raise HTTPException(404, "Note not found.")
    return {"ok": True}


@app.post("/api/notes/{nid}/action/{action}")
def note_action(nid: int, action: str):
    with db() as c:
        r = c.execute("SELECT * FROM notes WHERE id=?", (nid,)).fetchone()
        if not r:
            raise HTTPException(404, "Note not found.")
        if action == "read":
            c.execute("UPDATE notes SET is_read=1-is_read WHERE id=?", (nid,))
        elif action == "important":
            c.execute("UPDATE notes SET important=1-important WHERE id=?", (nid,))
        elif action == "bookmark":
            c.execute("UPDATE notes SET bookmarked=1-bookmarked WHERE id=?", (nid,))
        elif action == "revision":
            if r["in_revision"]:
                c.execute("UPDATE notes SET in_revision=0,next_review='' WHERE id=?", (nid,))
            else:
                nxt = (dt.date.today() + dt.timedelta(days=INTERVALS[0])).isoformat()
                c.execute("UPDATE notes SET in_revision=1,rev_stage=0,next_review=? WHERE id=?", (nxt, nid))
        elif action == "revised":
            stage = min(r["rev_stage"] + 1, len(INTERVALS) - 1)
            nxt = (dt.date.today() + dt.timedelta(days=INTERVALS[stage])).isoformat()
            c.execute("UPDATE notes SET in_revision=1,rev_stage=?,next_review=?,last_revised=?,is_read=1 WHERE id=?",
                      (stage, nxt, now(), nid))
        else:
            raise HTTPException(400, "Unknown action.")
        return row(c.execute("SELECT * FROM notes WHERE id=?", (nid,)).fetchone())


@app.get("/api/notes")
def list_notes(q: str = "", subject: str = "", gs: str = "", category: str = "", date_from: str = "",
               date_to: str = "", view: str = "all", limit: int = 200):
    where, args = [], []
    if q:
        for term in q.split():
            like = f"%{term}%"
            where.append("(title LIKE ? OR content LIKE ? OR tags LIKE ? OR subject LIKE ? OR subtopic LIKE ? "
                         "OR syllabus LIKE ? OR gs_paper LIKE ? OR newspaper LIKE ? OR personal LIKE ?)")
            args += [like] * 9
    if subject:
        where.append("subject=?"); args.append(subject)
    if gs:
        where.append("gs_paper=?"); args.append(gs)
    if category:
        where.append("(category=? OR category='Both')"); args.append(category)
    if date_from:
        where.append("pub_date>=?"); args.append(date_from)
    if date_to:
        where.append("pub_date<=?"); args.append(date_to)
    views = {"bookmarks": "bookmarked=1", "important": "important=1", "revision": "in_revision=1",
             "due": f"in_revision=1 AND next_review<='{today()}'",
             "recent_revised": "last_revised!=''", "tn": "subject='Tamil Nadu Current Affairs'"}
    if view in views:
        where.append(views[view])
    order = "last_revised DESC" if view == "recent_revised" else ("next_review ASC" if view in ("revision", "due") else "created_at DESC")
    sql = "SELECT * FROM notes" + (" WHERE " + " AND ".join(where) if where else "") + f" ORDER BY {order} LIMIT ?"
    with db() as c:
        return [row(r) for r in c.execute(sql, args + [limit]).fetchall()]


@app.get("/api/dashboard")
def dashboard():
    with db() as c:
        one = lambda s, *a: c.execute(s, a).fetchone()[0]
        return {
            "total": one("SELECT COUNT(*) FROM notes"),
            "today": one("SELECT COUNT(*) FROM notes WHERE pub_date=? OR created_at LIKE ?", today(), today() + "%"),
            "pending_revision": one("SELECT COUNT(*) FROM notes WHERE in_revision=1 AND next_review<=?", today()),
            "by_subject": [dict(r) for r in c.execute(
                "SELECT subject, COUNT(*) n FROM notes GROUP BY subject ORDER BY n DESC")],
            "recent": [row(r) for r in c.execute("SELECT * FROM notes ORDER BY created_at DESC LIMIT 5")],
        }


app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(BASE / "static" / "index.html")
