"""SQLite access (plain sqlite3, no ORM) and schema creation (PRD section 10)."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from app.config import get_settings
from app.face.matcher import Gallery

SCHEMA = """
CREATE TABLE IF NOT EXISTS persons (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    nim        TEXT NOT NULL UNIQUE,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    model_name TEXT NOT NULL,
    embedding  BLOB NOT NULL,          -- float32 vector stored as raw bytes
    image_path TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime'))
);

CREATE TABLE IF NOT EXISTS sessions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL,
    started_at TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    ended_at   TEXT,
    is_open    INTEGER NOT NULL DEFAULT 1
);

-- At most one open session, enforced by the database itself (is_open can only be 0 or 1).
CREATE UNIQUE INDEX IF NOT EXISTS one_open_session ON sessions(is_open) WHERE is_open = 1;

CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    person_id  INTEGER NOT NULL REFERENCES persons(id) ON DELETE CASCADE,
    timestamp  TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    distance   REAL NOT NULL,
    UNIQUE (session_id, person_id)
);

CREATE TABLE IF NOT EXISTS unknown_events (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id       INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    timestamp        TEXT NOT NULL DEFAULT (datetime('now', 'localtime')),
    nearest_distance REAL NOT NULL
);
"""


def connect(db_path: Path | str) -> sqlite3.Connection:
    """Open a new connection. Use one per request/operation (safe with FastAPI's threadpool)."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")  # SQLite ignores foreign keys unless enabled per connection
    return conn


@contextmanager
def open_db() -> Iterator[sqlite3.Connection]:
    """A short-lived connection to the configured database, for one request.

    Open it inside the endpoint (not in a FastAPI dependency): sqlite3 connections must be used
    in the thread that created them, and FastAPI may run dependencies in another thread.
    """
    conn = connect(get_settings().db_path)
    try:
        yield conn
    finally:
        conn.close()


def embedding_to_blob(embedding: np.ndarray) -> bytes:
    """Serialize an embedding as raw float32 bytes (the face_embeddings.embedding column)."""
    return np.asarray(embedding, dtype=np.float32).tobytes()


def blob_to_embedding(blob: bytes) -> np.ndarray:
    """Inverse of embedding_to_blob. The copy makes the array writable (frombuffer is read-only)."""
    return np.frombuffer(blob, dtype=np.float32).copy()


def load_gallery(conn: sqlite3.Connection, model_name: str) -> Gallery:
    """Build a Gallery from the embeddings stored for `model_name` only.

    Embeddings of different models must never be compared with each other, hence the filter.
    """
    rows = conn.execute(
        "SELECT person_id, embedding FROM face_embeddings WHERE model_name = ? ORDER BY person_id, id",
        (model_name,),
    ).fetchall()
    by_person: dict[int, list[np.ndarray]] = {}
    for row in rows:
        by_person.setdefault(row["person_id"], []).append(blob_to_embedding(row["embedding"]))
    gallery = Gallery()
    for person_id, vectors in by_person.items():
        gallery.add(person_id, np.vstack(vectors))
    return gallery


def load_people(conn: sqlite3.Connection) -> dict[int, tuple[str, str]]:
    """Map person_id -> (nim, name)."""
    rows = conn.execute("SELECT id, nim, name FROM persons").fetchall()
    return {row["id"]: (row["nim"], row["name"]) for row in rows}


def init_db(db_path: Path | str) -> None:
    """Create the 5 tables if they do not exist yet. Safe to call repeatedly."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        conn.executescript(SCHEMA)
        conn.commit()
    finally:
        conn.close()
