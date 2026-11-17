"""Recognition: model loading, POST /api/recognize, GET /api/kiosk/today (PRD sections 5 and 9).

The face model is loaded once, in a background thread started from the lifespan, so the server
answers immediately and /api/health can report model_ready=false while TensorFlow is loading.
"""

import logging
import os
import sqlite3
import threading
import time
from dataclasses import dataclass, field

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel

from app.config import Settings
from app.db import connect, load_gallery
from app.face.engine import largest_face
from app.face.matcher import ConfirmationCounter, Gallery, UnknownRunTracker, decide

logger = logging.getLogger(__name__)
router = APIRouter()


@dataclass
class RecognitionState:
    """Everything the recognize endpoint needs, shared by the whole server (one kiosk)."""

    settings: Settings
    counter: ConfirmationCounter
    unknown_tracker: UnknownRunTracker
    engine: object | None = None
    gallery: Gallery = field(default_factory=Gallery)
    model_ready: bool = False
    model_error: str | None = None
    session_id: int | None = None  # session seen on the previous frame
    lock: threading.Lock = field(default_factory=threading.Lock)  # one frame at a time
    loader: threading.Thread | None = None


def create_engine(settings: Settings):
    """Build the real FaceEngine. Tests replace this function with a fake."""
    from app.face.engine import FaceEngine  # imported lazily: TensorFlow takes seconds to import

    return FaceEngine(settings.model_name, settings.detector_backend)


def reload_gallery(state: RecognitionState) -> None:
    """Rebuild the gallery from the database (active model only) and swap it in."""
    conn = connect(state.settings.db_path)
    try:
        gallery = load_gallery(conn, state.settings.model_name)
    finally:
        conn.close()
    state.gallery = gallery  # replacing the reference is atomic; no lock needed for readers


def _load_model(state: RecognitionState) -> None:
    try:
        reload_gallery(state)
        state.engine = create_engine(state.settings)
        state.model_ready = True
        logger.info("Face model ready: %s / %s, %d people in gallery",
                    state.settings.model_name, state.settings.detector_backend, len(state.gallery))
    except Exception as exc:  # report the failure through /api/health instead of crashing the server
        state.model_error = f"{type(exc).__name__}: {exc}"
        logger.exception("Loading the face model failed")


def start_model_loading(settings: Settings) -> RecognitionState:
    state = RecognitionState(
        settings=settings,
        counter=ConfirmationCounter(settings.confirm_frames),
        unknown_tracker=UnknownRunTracker(settings.confirm_frames),
    )
    state.loader = threading.Thread(target=_load_model, args=(state,), name="model-loader", daemon=True)
    state.loader.start()
    return state


def _open_session(conn: sqlite3.Connection) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT id, name, started_at FROM sessions WHERE is_open = 1 ORDER BY id DESC LIMIT 1"
    ).fetchone()


def _reset_streaks(state: RecognitionState) -> None:
    state.counter.reset()
    state.unknown_tracker.reset()


def _process_frame(state: RecognitionState, conn: sqlite3.Connection, image_bytes: bytes) -> dict:
    settings = state.settings
    threshold = settings.threshold

    session = _open_session(conn)
    if session is None:
        _reset_streaks(state)
        state.session_id = None
        return {"status": "no_session", "threshold": threshold}
    if session["id"] != state.session_id:  # a session was opened or replaced: start counting afresh
        _reset_streaks(state)
        state.session_id = session["id"]

    if not state.model_ready:
        raise HTTPException(status_code=503, detail="model_not_ready")

    face = largest_face(state.engine.embed(image_bytes))
    if face is None:
        state.counter.update(None)
        state.unknown_tracker.reset()  # a frame without a face ends an unknown run
        return {"status": "no_face", "threshold": threshold}

    distances = state.gallery.distances(face["embedding"], settings.gallery_strategy)
    person_id, nearest = decide(distances, threshold)

    person = None
    if person_id is not None:
        person = conn.execute("SELECT name, nim FROM persons WHERE id = ?", (person_id,)).fetchone()

    if person is None:  # unknown (or a person deleted since the gallery was loaded)
        state.counter.update(None)
        response = {"status": "unknown", "threshold": threshold, "area": face["area"]}
        if nearest is not None:  # None only when the gallery is empty
            response["distance"] = nearest
            event_distance = state.unknown_tracker.update_unknown(nearest)
            if event_distance is not None:
                # Only time + distance are stored; the frame itself is never saved.
                with conn:
                    conn.execute(
                        "INSERT INTO unknown_events (session_id, nearest_distance) VALUES (?, ?)",
                        (session["id"], event_distance),
                    )
        return response

    state.unknown_tracker.reset()  # a recognised member ends an unknown run
    count = state.counter.update(person_id)
    response = {
        "status": "confirming",
        "name": person["name"],
        "nim": person["nim"],
        "distance": nearest,
        "threshold": threshold,
        "count": count,
        "area": face["area"],  # face position in the sent frame (pixels), for the kiosk's box; no image data
    }
    if count < state.counter.required:
        return response

    response["status"] = "recognized"
    already = conn.execute(
        "SELECT 1 FROM attendance WHERE session_id = ? AND person_id = ?", (session["id"], person_id)
    ).fetchone()
    inserted = False
    if already is None:
        with conn:
            cur = conn.execute(  # UNIQUE(session_id, person_id) is the second safety net
                "INSERT OR IGNORE INTO attendance (session_id, person_id, distance) VALUES (?, ?, ?)",
                (session["id"], person_id, nearest),
            )
        inserted = cur.rowcount == 1
    if inserted:
        response["recorded"] = True
    else:
        response["already_recorded"] = True
    return response


@router.post("/api/recognize")
def recognize(request: Request, frame: UploadFile = File(...)) -> dict:
    """Receive one webcam frame (multipart field "frame") and return the recognition result."""
    started = time.perf_counter()
    state: RecognitionState = request.app.state.recognition
    image_bytes = frame.file.read()
    with state.lock:
        conn = connect(state.settings.db_path)
        try:
            result = _process_frame(state, conn, image_bytes)
        finally:
            conn.close()
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    return result


@router.get("/api/kiosk/today")
def kiosk_today(request: Request) -> dict:
    """Kiosk data: the open session, who is recorded, every member's status, and the active config.

    `attendees` = recorded people (name, NIM, time). `members` = all registered people in registration
    order with their time (null = not present yet); names only, no NIM. `config` is what the kiosk shows.
    """
    settings = request.app.state.recognition.settings
    config = {
        "model": settings.model_name,
        "detector": settings.detector_backend,
        "threshold": settings.threshold,
        "confirm_frames": settings.confirm_frames,
    }
    conn = connect(settings.db_path)
    try:
        session = _open_session(conn)
        if session is None:
            return {"session": None, "attendees": [], "members": [], "config": config}
        rows = conn.execute(
            """
            SELECT p.name, p.nim, a.timestamp
            FROM attendance a JOIN persons p ON p.id = a.person_id
            WHERE a.session_id = ?
            ORDER BY a.timestamp, a.id
            """,
            (session["id"],),
        ).fetchall()
        member_rows = conn.execute(
            """
            SELECT p.name, a.timestamp
            FROM persons p LEFT JOIN attendance a ON a.person_id = p.id AND a.session_id = ?
            ORDER BY p.id
            """,
            (session["id"],),
        ).fetchall()
    finally:
        conn.close()
    return {
        "session": {"id": session["id"], "name": session["name"], "started_at": session["started_at"]},
        "attendees": [{"name": r["name"], "nim": r["nim"], "time": r["timestamp"][11:19]} for r in rows],
        "members": [
            {"name": r["name"], "time": r["timestamp"][11:19] if r["timestamp"] else None} for r in member_rows
        ],
        "config": config,
    }


# ---- temporary, development only (removed in Prompt 8 when admin sessions exist) ---------------

class DevSessionIn(BaseModel):
    name: str = "Sesi Dev"


@router.post("/api/dev/open-session")
def dev_open_session(request: Request, body: DevSessionIn | None = None) -> dict:
    """Open a session without login. Only works when the environment variable DEV=1."""
    if os.getenv("DEV") != "1":
        raise HTTPException(status_code=404, detail="Not Found")
    name = (body.name if body else "Sesi Dev").strip() or "Sesi Dev"
    conn = connect(request.app.state.recognition.settings.db_path)
    try:
        session = _open_session(conn)
        created = session is None
        if created:  # keep the "at most one open session" rule
            with conn:
                cur = conn.execute("INSERT INTO sessions (name) VALUES (?)", (name,))
            session = conn.execute(
                "SELECT id, name, started_at FROM sessions WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
    finally:
        conn.close()
    return {"id": session["id"], "name": session["name"], "started_at": session["started_at"], "created": created}
