"""Members and their gallery photos (PRD section 7 F1 and section 9). Admin only.

A photo is accepted only if it contains exactly one significant face: detections smaller than
BACKGROUND_FACE_RATIO x the largest one (people walking by in a classroom, small false detections)
are ignored, and so is any second face narrower than quality.MIN_FACE_WIDTH of the frame; a second
face of similar, usable size is rejected. It is stored in <FACES_DIR>/<person_id>/
(so embeddings can be recomputed if the model changes) together with its embedding for the active
model, and the in-memory gallery is refreshed right away, so the person is recognised immediately.
"""

import logging
import shutil
import sqlite3
import threading
import uuid
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field, field_validator

from app.auth import require_admin
from app.config import Settings, project_relative
from app.db import embedding_to_blob, open_db
from app.face.engine import significant_faces
from app.face.matcher import decide
from app.face.quality import MIN_FACE_WIDTH, check_face_quality
from app.routers.recognize import RecognitionState, reload_gallery

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/persons", tags=["persons"], dependencies=[Depends(require_admin)])

MAX_PHOTOS = 20  # PRD: 15-20 gallery photos per member
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
JPEG_MAGIC = b"\xff\xd8\xff"
NIM_PATTERN = r"^[A-Za-z0-9]{3,20}$"
# A detected face counts as a "second person" only if its box area is at least this fraction of the
# largest face. 0.25 = someone about twice as far from the camera (area scales with 1/distance^2).
# Design parameter, not an evaluation result.
BACKGROUND_FACE_RATIO = 0.25

_upload_lock = threading.Lock()  # keeps "count < 20 -> save" atomic if two uploads arrive at once


# ---- helpers ----------------------------------------------------------------------------------

def _state(request: Request) -> RecognitionState:
    return request.app.state.recognition


def _get_person(conn: sqlite3.Connection, person_id: int) -> sqlite3.Row:
    row = conn.execute("SELECT id, name, nim, created_at FROM persons WHERE id = ?", (person_id,)).fetchone()
    if row is None:
        raise HTTPException(status_code=404, detail="person_not_found")
    return row


def _photo_count(conn: sqlite3.Connection, person_id: int, model_name: str) -> int:
    return conn.execute(
        "SELECT COUNT(*) FROM face_embeddings WHERE person_id = ? AND model_name = ?", (person_id, model_name)
    ).fetchone()[0]


def _person_dir(settings: Settings, person_id: int) -> Path:
    return settings.faces_dir / str(person_id)  # person_id is an int, so this cannot escape faces_dir


def _remove_photos(settings: Settings, person_id: int) -> None:
    folder = _person_dir(settings, person_id)
    if not folder.exists():
        return
    try:
        shutil.rmtree(folder)
    except OSError:  # e.g. a file opened by another program on Windows; the DB rows are already gone
        logger.warning("Could not delete photo folder %s", folder, exc_info=True)


def _reject(reason: str, message: str, **extra) -> HTTPException:
    """422 for a frame that cannot be used; `message` is shown as-is in the admin page."""
    return HTTPException(status_code=422, detail={"reason": reason, "message": message, **extra})


# ---- members ----------------------------------------------------------------------------------

class PersonIn(BaseModel):
    name: str = Field(max_length=100)
    nim: str = Field(pattern=NIM_PATTERN)
    consent: bool

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, value: str) -> str:
        value = " ".join(value.split())  # trim and collapse inner whitespace
        if not value:
            raise ValueError("name must not be blank")
        return value

    @field_validator("nim", mode="before")
    @classmethod
    def _strip_nim(cls, value):
        return value.strip() if isinstance(value, str) else value

    @field_validator("consent")
    @classmethod
    def _consent_given(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError("the face owner's consent is required")
        return value


@router.get("")
def list_persons(request: Request) -> list[dict]:
    """Registered members in registration order, with photo count for the active model."""
    model_name = _state(request).settings.model_name
    with open_db() as conn:
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.nim, p.created_at,
                   (SELECT COUNT(*) FROM face_embeddings f WHERE f.person_id = p.id AND f.model_name = ?) AS photo_count,
                   EXISTS (SELECT 1 FROM attendance a WHERE a.person_id = p.id) AS has_attendance
            FROM persons p
            ORDER BY p.id
            """,
            (model_name,),
        ).fetchall()
    return [
        {
            "id": r["id"],
            "name": r["name"],
            "nim": r["nim"],
            "created_at": r["created_at"],
            "photo_count": r["photo_count"],
            "has_attendance": bool(r["has_attendance"]),
        }
        for r in rows
    ]


@router.post("", status_code=201)
def create_person(body: PersonIn) -> dict:
    with open_db() as conn:
        if conn.execute("SELECT 1 FROM persons WHERE nim = ?", (body.nim,)).fetchone():
            raise HTTPException(status_code=409, detail="nim_already_registered")
        try:
            with conn:
                cursor = conn.execute("INSERT INTO persons (name, nim) VALUES (?, ?)", (body.name, body.nim))
        except sqlite3.IntegrityError:  # lost a race with an identical request
            raise HTTPException(status_code=409, detail="nim_already_registered")
        row = _get_person(conn, cursor.lastrowid)
    return {
        "id": row["id"], "name": row["name"], "nim": row["nim"], "created_at": row["created_at"],
        "photo_count": 0, "has_attendance": False,
    }


@router.delete("/{person_id}")
def delete_person(person_id: int, request: Request) -> dict:
    """Delete a member who has never attended. Members with attendance history must use re-registration."""
    state = _state(request)
    with open_db() as conn:
        _get_person(conn, person_id)
        if conn.execute("SELECT 1 FROM attendance WHERE person_id = ? LIMIT 1", (person_id,)).fetchone():
            raise HTTPException(status_code=409, detail="person_has_attendance")
        with conn:
            conn.execute("DELETE FROM persons WHERE id = ?", (person_id,))  # embeddings go too (ON DELETE CASCADE)
    _remove_photos(state.settings, person_id)
    reload_gallery(state)
    return {"deleted": True}


@router.delete("/{person_id}/faces")
def reset_faces(person_id: int, request: Request) -> dict:
    """Re-registration: remove all photos and embeddings (every model); the member and attendance stay."""
    state = _state(request)
    with open_db() as conn:
        _get_person(conn, person_id)
        with conn:
            removed = conn.execute("DELETE FROM face_embeddings WHERE person_id = ?", (person_id,)).rowcount
    _remove_photos(state.settings, person_id)
    reload_gallery(state)
    return {"removed_embeddings": removed, "photo_count": 0}


# ---- gallery photos ---------------------------------------------------------------------------

def _looks_like_other_member(state: RecognitionState, person_id: int, embedding: np.ndarray) -> int | None:
    """person_id of another member this face matches better than the one being registered, or None."""
    distances = state.gallery.distances(embedding, state.settings.gallery_strategy)
    own = distances.pop(person_id, None)
    other_id, other_distance = decide(distances, state.settings.threshold)
    if other_id is None or (own is not None and own <= other_distance):
        return None
    return other_id


@router.post("/{person_id}/faces", status_code=201)
def add_face(person_id: int, request: Request, frame: UploadFile = File(...), strict: bool = False) -> dict:
    """Add one registration frame. Rejected (422) unless exactly one face is detected.

    strict=true (automatic capture) also rejects frames that are badly framed, badly lit or blurry, and
    faces that match another member better. The frame that is checked is the very frame that is saved.
    """
    state = _state(request)
    settings = state.settings
    data = frame.file.read(MAX_UPLOAD_BYTES + 1)

    with _upload_lock, open_db() as conn:
        _get_person(conn, person_id)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail="frame_too_large")
        if not data.startswith(JPEG_MAGIC):
            raise HTTPException(status_code=415, detail="frame_must_be_jpeg")
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise _reject("invalid_image", "Gambar tidak bisa dibaca. Coba ambil foto lagi.")

        count = _photo_count(conn, person_id, settings.model_name)
        if count >= MAX_PHOTOS:
            raise HTTPException(status_code=409, detail="max_photos_reached")
        if not state.model_ready:
            raise HTTPException(status_code=503, detail="model_not_ready")

        faces = significant_faces(state.engine.embed(data), BACKGROUND_FACE_RATIO)  # largest first
        # A second face narrower than the smallest face auto-capture would accept is background too
        # (small false detections of objects, often in pairs, when the real face is not detected).
        min_width = MIN_FACE_WIDTH * image.shape[1]
        faces = faces[:1] + [f for f in faces[1:] if f["area"]["w"] >= min_width]
        if not faces:
            raise _reject("no_face", "Wajah tidak terdeteksi. Pastikan wajah terlihat jelas dan cukup terang.")
        if len(faces) > 1:
            raise _reject(
                "multiple_faces",
                f"Terdeteksi {len(faces)} wajah. Pastikan hanya satu orang di depan kamera.",
                faces=len(faces),
            )
        if strict:
            problem = check_face_quality(image, faces[0]["area"])
            if problem is not None:
                raise _reject(*problem)
            other_id = _looks_like_other_member(state, person_id, faces[0]["embedding"])
            if other_id is not None:
                other = _get_person(conn, other_id)["name"]
                raise _reject("other_member", f"Wajah ini lebih mirip {other}. Pastikan orang yang didaftarkan benar.")

        folder = _person_dir(settings, person_id)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{uuid.uuid4().hex[:6]}.jpg"
        path.write_bytes(data)  # the original bytes, so a later model change sees exactly the same pixels
        try:
            with conn:
                cursor = conn.execute(
                    "INSERT INTO face_embeddings (person_id, model_name, embedding, image_path) VALUES (?, ?, ?, ?)",
                    (person_id, settings.model_name, embedding_to_blob(faces[0]["embedding"]), project_relative(path)),
                )
        except Exception:
            path.unlink(missing_ok=True)  # no orphan photo without an embedding
            raise

    reload_gallery(state)  # recognised in the kiosk from the next frame on
    # "strict" is echoed so the page can tell that this server really performed the checks
    return {"photo_count": count + 1, "max_photos": MAX_PHOTOS, "embedding_id": cursor.lastrowid, "strict": strict}
