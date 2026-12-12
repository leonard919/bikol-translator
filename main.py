"""FastAPI middleware for the Virac Bikol <-> English / Tagalog translator (Phase 3).

Run:  uvicorn main:app --host 0.0.0.0 --port 8000
"""
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from translator import LANGUAGES, Translator, clean

BASE_DIR = Path(__file__).resolve().parent
ADAPTER_DIR = os.getenv("ADAPTER_DIR", str(BASE_DIR / "adapter"))
DB_PATH = os.getenv("FEEDBACK_DB", str(BASE_DIR / "feedback.db"))
NUM_BEAMS = int(os.getenv("NUM_BEAMS", "2"))       # 2 = fast; raise to 4 for slightly better quality
ctx = {}

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at            TEXT DEFAULT CURRENT_TIMESTAMP,
    source_lang           TEXT NOT NULL,
    target_lang           TEXT NOT NULL,
    source_text           TEXT NOT NULL,
    model_translation     TEXT NOT NULL,
    suggested_translation TEXT,
    comment               TEXT,
    confidence_score      REAL
)"""


def run_sql(sql, params=(), fetch=False):
    with closing(sqlite3.connect(DB_PATH)) as con:
        con.row_factory = sqlite3.Row
        with con:                                    # commits on success
            cur = con.execute(sql, params)
            return [dict(r) for r in cur.fetchall()] if fetch else cur.lastrowid


@asynccontextmanager
async def lifespan(app: FastAPI):
    run_sql(SCHEMA)
    ctx["translator"] = Translator(ADAPTER_DIR, NUM_BEAMS)     # loads the model once at startup
    yield
    ctx.clear()


app = FastAPI(title="Bikol Translator API", version="1.0", lifespan=lifespan)


# ---------- consistent error format ----------
@app.exception_handler(StarletteHTTPException)
async def http_error(request, exc):
    return JSONResponse({"status": "error", "message": str(exc.detail)}, status_code=exc.status_code)


@app.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    msg = "; ".join(f"{'.'.join(map(str, e['loc'][1:]))}: {e['msg']}" for e in exc.errors())
    return JSONResponse({"status": "error", "message": f"Invalid request - {msg}"}, status_code=422)


# ---------- schemas ----------
class TranslateRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=600)
    source_lang: str
    target_lang: str


class FeedbackRequest(BaseModel):
    source_text: str = Field(..., min_length=1, max_length=600)
    source_lang: str
    target_lang: str
    model_translation: str = Field(..., min_length=1, max_length=2000)
    suggested_translation: Optional[str] = Field(None, max_length=2000)
    comment: Optional[str] = Field(None, max_length=1000)
    confidence_score: Optional[float] = None


def check_langs(src: str, tgt: str):
    for code in (src, tgt):
        if code not in LANGUAGES:
            raise HTTPException(400, f"Unsupported language '{code}'. Use one of: {', '.join(LANGUAGES)}")
    if src == tgt:
        raise HTTPException(400, "source_lang and target_lang must be different")


# ---------- routes ----------
@app.get("/", include_in_schema=False)
def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/api/v1/health")
def health():
    t = ctx["translator"]
    return {"status": "ok", "device": t.device, "num_beams": t.num_beams}


@app.get("/api/v1/languages")
def languages():
    return [{"code": code, "name": name} for code, name in LANGUAGES.items()]


@app.post("/api/v1/translate")
def translate(req: TranslateRequest):
    check_langs(req.source_lang, req.target_lang)
    text = clean(req.source_text)
    if not text:
        raise HTTPException(400, "source_text is empty")
    translated, confidence, latency_ms = ctx["translator"].translate(text, req.source_lang, req.target_lang)
    return {
        "status": "success",
        "translated_text": translated,
        "confidence_score": confidence,
        "inference_latency_ms": latency_ms,
    }


@app.post("/api/v1/feedback", status_code=201)
def submit_feedback(fb: FeedbackRequest):
    check_langs(fb.source_lang, fb.target_lang)
    new_id = run_sql(
        "INSERT INTO feedback (source_lang, target_lang, source_text, model_translation,"
        " suggested_translation, comment, confidence_score) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (fb.source_lang, fb.target_lang, fb.source_text, fb.model_translation,
         fb.suggested_translation or None, fb.comment or None, fb.confidence_score),
    )
    return {"status": "success", "feedback_id": new_id}


@app.get("/api/v1/feedback")
def list_feedback(limit: int = 50):
    rows = run_sql("SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (min(max(limit, 1), 500),), fetch=True)
    return {"status": "success", "count": len(rows), "items": rows}
