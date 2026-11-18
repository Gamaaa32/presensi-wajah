"""Members and gallery photos: /api/persons (admin only, face engine faked, photos in tmp_path)."""

import threading

import cv2
import numpy as np
import pytest

from app.config import get_settings
from app.db import blob_to_embedding, connect, embedding_to_blob
from app.routers import persons as persons_module
from app.routers import recognize as recognize_module
from tests.conftest import ADMIN_PASSWORD, ADMIN_USERNAME, FakeEngine

DIM = 8
MODEL = "Facenet512"


def vec(*values):
    out = np.zeros(DIM, dtype=np.float32)
    out[: len(values)] = values
    return out


def face(embedding, w=120, h=120):
    return {"embedding": embedding, "area": {"x": 10, "y": 10, "w": w, "h": h}, "confidence": 0.99}


def jpeg(seed=0):
    """A real, decodable JPEG of a plain synthetic image (no real face)."""
    img = np.full((240, 320, 3), 100 + seed, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def rows(sql, *params):
    conn = connect(get_settings().db_path)
    try:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def run(sql, *params):
    conn = connect(get_settings().db_path)
    try:
        with conn:
            return conn.execute(sql, params).lastrowid
    finally:
        conn.close()


def person_dir(person_id):
    return get_settings().faces_dir / str(person_id)


@pytest.fixture
def client(fake_engine, admin_client):
    return admin_client


def create(client, name="Muhammad Fariel Mugeni", nim="2902635613", consent=True):
    return client.post("/api/persons", json={"name": name, "nim": nim, "consent": consent})


def upload(client, engine, person_id, faces, data=None):
    engine.queue.append(faces)
    return client.post(f"/api/persons/{person_id}/faces", files={"frame": ("f.jpg", data or jpeg(), "image/jpeg")})


# ---- login required ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "method, path",
    [("get", "/api/persons"), ("post", "/api/persons"), ("delete", "/api/persons/1"),
     ("delete", "/api/persons/1/faces"), ("post", "/api/persons/1/faces")],
)
def test_endpoints_require_login(start_app, admin_env, method, path):
    response = getattr(start_app(), method)(path)
    assert response.status_code == 401


# ---- creating members -------------------------------------------------------------------------

def test_create_person(client):
    response = create(client, name="  Muhammad   Fariel  Mugeni ", nim=" 2902635613 ")
    assert response.status_code == 201
    body = response.json()
    assert (body["name"], body["nim"], body["photo_count"], body["has_attendance"]) == (
        "Muhammad Fariel Mugeni", "2902635613", 0, False,
    )
    assert client.get("/api/persons").json() == [body]


@pytest.mark.parametrize("consent", [False, None, "tidak"])
def test_consent_is_required(client, consent):
    payload = {"name": "Ani", "nim": "2501000001"}
    if consent is not None:
        payload["consent"] = consent
    assert client.post("/api/persons", json=payload).status_code == 422
    assert rows("SELECT COUNT(*) FROM persons") == [(0,)]


@pytest.mark.parametrize(
    "name, nim",
    [("", "2501000001"), ("   ", "2501000001"), ("x" * 101, "2501000001"),
     ("Ani", ""), ("Ani", "12"), ("Ani", "2501 0001"), ("Ani", "../../etc"), ("Ani", "1" * 21)],
)
def test_invalid_name_or_nim_is_422(client, name, nim):
    assert create(client, name=name, nim=nim).status_code == 422


def test_duplicate_nim_is_409(client):
    create(client)
    response = create(client, name="Orang Lain")
    assert response.status_code == 409
    assert response.json() == {"detail": "nim_already_registered"}


# ---- uploading photos -------------------------------------------------------------------------

def test_one_face_is_saved_as_file_and_embedding(client, fake_engine):
    person_id = create(client).json()["id"]
    data = jpeg(seed=7)

    response = upload(client, fake_engine, person_id, [face(vec(1, 0))], data=data)

    assert response.status_code == 201
    assert response.json()["photo_count"] == 1 and response.json()["max_photos"] == 20
    files = list(person_dir(person_id).glob("*.jpg"))
    assert len(files) == 1 and files[0].read_bytes() == data  # the exact bytes that were sent
    stored = rows("SELECT person_id, model_name, embedding, image_path FROM face_embeddings")
    assert len(stored) == 1
    assert stored[0][:2] == (person_id, MODEL)
    assert np.array_equal(blob_to_embedding(stored[0][2]), vec(1, 0))
    assert stored[0][3] == files[0].as_posix()  # tmp folder lies outside the project, so the path is absolute here
    assert client.get("/api/persons").json()[0]["photo_count"] == 1


@pytest.mark.parametrize(
    "faces, reason",
    [([], "no_face"), ([face(vec(1)), face(vec(0, 1))], "multiple_faces")],
    ids=["no_face", "two_faces"],
)
def test_frames_without_exactly_one_face_are_rejected_and_nothing_is_saved(client, fake_engine, faces, reason):
    person_id = create(client).json()["id"]

    response = upload(client, fake_engine, person_id, faces)

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["reason"] == reason and detail["message"]
    if reason == "multiple_faces":
        assert detail["faces"] == 2 and "2 wajah" in detail["message"]
    assert rows("SELECT COUNT(*) FROM face_embeddings") == [(0,)]
    assert not person_dir(person_id).exists() or list(person_dir(person_id).iterdir()) == []


def test_non_jpeg_corrupt_and_oversized_frames(client, fake_engine, monkeypatch):
    person_id = create(client).json()["id"]
    ok, png = cv2.imencode(".png", np.zeros((10, 10, 3), dtype=np.uint8))

    assert upload(client, fake_engine, person_id, [face(vec(1))], data=png.tobytes()).status_code == 415
    corrupt = upload(client, fake_engine, person_id, [face(vec(1))], data=b"\xff\xd8\xff" + b"rusak" * 10)
    assert corrupt.status_code == 422 and corrupt.json()["detail"]["reason"] == "invalid_image"
    monkeypatch.setattr(persons_module, "MAX_UPLOAD_BYTES", 100)
    assert upload(client, fake_engine, person_id, [face(vec(1))]).status_code == 413
    assert rows("SELECT COUNT(*) FROM face_embeddings") == [(0,)]
    assert fake_engine.calls == 0  # bad uploads never reach the face model


def test_upload_for_unknown_person_is_404(client, fake_engine):
    assert upload(client, fake_engine, 999, [face(vec(1))]).status_code == 404


def test_missing_frame_is_422(client):
    person_id = create(client).json()["id"]
    assert client.post(f"/api/persons/{person_id}/faces").status_code == 422


def test_upload_while_model_is_loading_is_503(start_app, admin_env, monkeypatch):
    release = threading.Event()
    engine = FakeEngine()

    def slow_engine(settings):
        release.wait(timeout=5)
        return engine

    monkeypatch.setattr(recognize_module, "create_engine", slow_engine)
    client = start_app(wait=False)
    client.post("/api/auth/login", json={"username": ADMIN_USERNAME, "password": ADMIN_PASSWORD})
    person_id = create(client).json()["id"]
    try:
        response = upload(client, engine, person_id, [face(vec(1))])
        assert response.status_code == 503 and response.json() == {"detail": "model_not_ready"}
    finally:
        release.set()
    client.app.state.recognition.loader.join(timeout=5)
    assert upload(client, engine, person_id, [face(vec(1))]).status_code == 201


def test_twenty_first_photo_is_refused(client, fake_engine):
    person_id = create(client).json()["id"]
    for i in range(20):
        assert upload(client, fake_engine, person_id, [face(vec(1, i / 100))]).json()["photo_count"] == i + 1

    response = upload(client, fake_engine, person_id, [face(vec(1))])

    assert response.status_code == 409 and response.json() == {"detail": "max_photos_reached"}
    assert len(list(person_dir(person_id).glob("*.jpg"))) == 20
    assert rows("SELECT COUNT(*) FROM face_embeddings") == [(20,)]


def test_photo_count_only_counts_the_active_model(client, fake_engine):
    person_id = create(client).json()["id"]
    upload(client, fake_engine, person_id, [face(vec(1))])
    run("INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (?, 'ArcFace', ?)",
        person_id, embedding_to_blob(vec(5)))
    assert client.get("/api/persons").json()[0]["photo_count"] == 1


# ---- recognised immediately (F1 "done" criterion) ---------------------------------------------

def _recognize(client, engine, faces):
    engine.queue.append(faces)
    return client.post("/api/recognize", files={"frame": ("f.jpg", b"x", "image/jpeg")}).json()


def test_new_member_is_recognised_right_after_registration(client, fake_engine):
    run("INSERT INTO sessions (name) VALUES ('Sesi 1')")
    person_id = create(client).json()["id"]
    assert _recognize(client, fake_engine, [face(vec(1, 0))])["status"] == "unknown"  # empty gallery so far

    upload(client, fake_engine, person_id, [face(vec(1, 0))])
    body = _recognize(client, fake_engine, [face(vec(1, 0.02))])

    assert body["status"] == "confirming"
    assert (body["name"], body["nim"]) == ("Muhammad Fariel Mugeni", "2902635613")


# ---- deleting and re-registering --------------------------------------------------------------

def test_delete_member_without_attendance(client, fake_engine):
    run("INSERT INTO sessions (name) VALUES ('Sesi 1')")
    person_id = create(client).json()["id"]
    upload(client, fake_engine, person_id, [face(vec(1, 0))])
    assert person_dir(person_id).exists()

    response = client.delete(f"/api/persons/{person_id}")

    assert response.status_code == 200
    assert rows("SELECT COUNT(*) FROM persons") == [(0,)]
    assert rows("SELECT COUNT(*) FROM face_embeddings") == [(0,)]
    assert not person_dir(person_id).exists()
    body = _recognize(client, fake_engine, [face(vec(1, 0))])
    assert body["status"] == "unknown" and "name" not in body  # gallery refreshed: no longer recognised


def test_member_with_attendance_cannot_be_deleted(client, fake_engine):
    session_id = run("INSERT INTO sessions (name) VALUES ('Sesi 1')")
    person_id = create(client).json()["id"]
    upload(client, fake_engine, person_id, [face(vec(1, 0))])
    run("INSERT INTO attendance (session_id, person_id, distance) VALUES (?, ?, 0.1)", session_id, person_id)
    assert client.get("/api/persons").json()[0]["has_attendance"] is True

    response = client.delete(f"/api/persons/{person_id}")

    assert response.status_code == 409 and response.json() == {"detail": "person_has_attendance"}
    assert rows("SELECT COUNT(*) FROM persons") == [(1,)]
    assert rows("SELECT COUNT(*) FROM attendance") == [(1,)]
    assert rows("SELECT COUNT(*) FROM face_embeddings") == [(1,)]
    assert person_dir(person_id).exists()


def test_delete_unknown_member_is_404(client):
    assert client.delete("/api/persons/999").status_code == 404
    assert client.delete("/api/persons/999/faces").status_code == 404


def test_reregistration_clears_photos_but_keeps_member_and_history(client, fake_engine):
    session_id = run("INSERT INTO sessions (name) VALUES ('Sesi 1')")
    person_id = create(client).json()["id"]
    for i in range(3):
        upload(client, fake_engine, person_id, [face(vec(1, i / 10))])
    run("INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (?, 'ArcFace', ?)",
        person_id, embedding_to_blob(vec(5)))
    run("INSERT INTO attendance (session_id, person_id, distance) VALUES (?, ?, 0.1)", session_id, person_id)

    response = client.delete(f"/api/persons/{person_id}/faces")

    assert response.status_code == 200
    assert response.json() == {"removed_embeddings": 4, "photo_count": 0}  # every model's embeddings
    assert rows("SELECT COUNT(*) FROM face_embeddings") == [(0,)]
    assert not person_dir(person_id).exists()
    assert rows("SELECT id FROM persons") == [(person_id,)]
    assert rows("SELECT COUNT(*) FROM attendance") == [(1,)]
    # not recognised until new photos are taken, then recognised again
    assert _recognize(client, fake_engine, [face(vec(1, 0))])["status"] == "unknown"
    upload(client, fake_engine, person_id, [face(vec(1, 0))])
    assert _recognize(client, fake_engine, [face(vec(1, 0))])["name"] == "Muhammad Fariel Mugeni"


def test_photos_of_other_members_are_untouched(client, fake_engine):
    a = create(client, name="Ani", nim="2501000001").json()["id"]
    b = create(client, name="Budi", nim="2501000002").json()["id"]
    upload(client, fake_engine, a, [face(vec(1, 0))])
    upload(client, fake_engine, b, [face(vec(0, 1))])

    client.delete(f"/api/persons/{a}/faces")

    assert not person_dir(a).exists()
    assert len(list(person_dir(b).glob("*.jpg"))) == 1
    assert rows("SELECT person_id FROM face_embeddings") == [(b,)]
