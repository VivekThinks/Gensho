"""SQLite storage for Gensho: series profiles, glossary terms, and a translation cache.

The database is one file (backend/gensho.db) created on first use. It uses only
Python's built-in sqlite3, so there is nothing to install.
"""

import hashlib
import json
import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

DB_PATH = Path(os.getenv("GENSHO_DB", Path(__file__).parent / "gensho.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    id         INTEGER PRIMARY KEY,
    name       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    summary    TEXT NOT NULL DEFAULT '',
    tone       TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS glossary (
    series_id INTEGER NOT NULL REFERENCES series(id) ON DELETE CASCADE,
    term      TEXT NOT NULL,
    hint      TEXT NOT NULL,
    source    TEXT NOT NULL DEFAULT 'agent',
    PRIMARY KEY (series_id, term)
);
CREATE TABLE IF NOT EXISTS characters (
    series_id INTEGER NOT NULL REFERENCES series(id) ON DELETE CASCADE,
    name      TEXT NOT NULL,
    notes     TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (series_id, name)
);
CREATE TABLE IF NOT EXISTS translation_cache (
    cache_key    TEXT PRIMARY KEY,
    translations TEXT NOT NULL,
    created_at   TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS ocr_cache (
    cache_key  TEXT PRIMARY KEY,
    detections TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
"""


@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _series_id(conn, name: str, create: bool = False) -> int | None:
    row = conn.execute("SELECT id FROM series WHERE name = ?", (name.strip(),)).fetchone()
    if row:
        return row["id"]
    if not create:
        return None
    return conn.execute("INSERT INTO series (name) VALUES (?)", (name.strip(),)).lastrowid


def get_series(name: str) -> dict | None:
    """Return the full profile for a series, or None if it doesn't exist."""
    with connect() as conn:
        sid = _series_id(conn, name)
        if sid is None:
            return None
        row = conn.execute("SELECT * FROM series WHERE id = ?", (sid,)).fetchone()
        glossary = {
            r["term"]: r["hint"]
            for r in conn.execute("SELECT term, hint FROM glossary WHERE series_id = ?", (sid,))
        }
        characters = {
            r["name"]: r["notes"]
            for r in conn.execute("SELECT name, notes FROM characters WHERE series_id = ?", (sid,))
        }
        return {
            "id": sid,
            "name": row["name"],
            "summary": row["summary"],
            "tone": row["tone"],
            "glossary": glossary,
            "characters": characters,
        }


def save_profile(
    name: str,
    summary: str = "",
    tone: str = "",
    glossary: dict[str, str] | None = None,
    characters: dict[str, str] | None = None,
    source: str = "agent",
) -> int:
    """Create or update a series. Terms you edited by hand are never overwritten."""
    with connect() as conn:
        sid = _series_id(conn, name, create=True)
        conn.execute(
            "UPDATE series SET summary = ?, tone = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
            (summary, tone, sid),
        )
        for term, hint in (glossary or {}).items():
            conn.execute(
                "INSERT INTO glossary (series_id, term, hint, source) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(series_id, term) DO UPDATE SET hint = excluded.hint, "
                "source = excluded.source WHERE glossary.source != 'user'",
                (sid, term.strip(), hint.strip(), source),
            )
        for char, notes in (characters or {}).items():
            conn.execute(
                "INSERT INTO characters (series_id, name, notes) VALUES (?, ?, ?) "
                "ON CONFLICT(series_id, name) DO UPDATE SET notes = excluded.notes",
                (sid, char.strip(), notes.strip()),
            )
        return sid


def set_term(name: str, term: str, hint: str) -> None:
    """Add or edit one glossary term by hand (marked 'user' so the agent keeps off it)."""
    with connect() as conn:
        sid = _series_id(conn, name, create=True)
        conn.execute(
            "INSERT INTO glossary (series_id, term, hint, source) VALUES (?, ?, ?, 'user') "
            "ON CONFLICT(series_id, term) DO UPDATE SET hint = excluded.hint, source = 'user'",
            (sid, term.strip(), hint.strip()),
        )


def delete_term(name: str, term: str) -> bool:
    with connect() as conn:
        sid = _series_id(conn, name)
        if sid is None:
            return False
        cur = conn.execute("DELETE FROM glossary WHERE series_id = ? AND term = ?", (sid, term))
        return cur.rowcount > 0


def cache_key(bubbles: list[dict], profile: dict | None) -> str:
    """Same Korean text + same series profile = same key, so a repeat page skips the AI call.

    The whole profile is part of the key, so editing a glossary term or re-running
    the agent automatically stops old cached translations from being reused.
    """
    texts = json.dumps([b["text"] for b in bubbles], ensure_ascii=False)
    prof = json.dumps(profile or {}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(f"{prof}|{texts}".encode()).hexdigest()


def cache_get(key: str) -> dict[int, str] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT translations FROM translation_cache WHERE cache_key = ?", (key,)
        ).fetchone()
    if not row:
        return None
    return {int(k): v for k, v in json.loads(row["translations"]).items()}


def cache_put(key: str, translations: dict[int, str]) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO translation_cache (cache_key, translations) VALUES (?, ?)",
            (key, json.dumps(translations, ensure_ascii=False)),
        )


def ocr_key(image, min_confidence: float) -> str:
    """Hash of the page's pixels (plus the OCR settings), so the same page is never read twice."""
    digest = hashlib.sha256(image.convert("RGB").tobytes())
    digest.update(f"|{image.width}x{image.height}|{min_confidence}|{os.getenv('OCR_DET_MODEL', '')}".encode())
    return digest.hexdigest()


def ocr_get(key: str) -> list[dict] | None:
    with connect() as conn:
        row = conn.execute("SELECT detections FROM ocr_cache WHERE cache_key = ?", (key,)).fetchone()
    return json.loads(row["detections"]) if row else None


def ocr_put(key: str, detections: list[dict]) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO ocr_cache (cache_key, detections) VALUES (?, ?)",
            (key, json.dumps(detections, ensure_ascii=False)),
        )