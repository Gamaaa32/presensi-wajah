"""POST /api/recognize, GET /api/kiosk/today and the temporary dev session endpoint (engine faked)."""

import re
import threading

import numpy as np
import pytest

from app.db import connect, embedding_to_blob, init_db
from app.face.matcher import cosine_distance
from app.routers import recognize as recognize_module
from tests.conftest import FakeEngine

DIM = 8
MODEL = "Facenet512"


def vec(*values):
    out = np.zeros(DIM, dtype=np.float32)
    out[: len(values)] = values
    return out


A = vec(1, 0)  # gallery embedding of Ani (person 1)
B = vec(0, 1)  # gallery embedding of Budi (person 2)
FAR = vec(-1, -1)  # far from both -> unknown


def face(embedding, w=100, h=100):
    return {"embedding": embedding, "area": {"x": 0, "y": 0, "w": w, "h": h}, "confidence": 0.9}


def nearest(embedding):
    return min(cosine_distance(embedding, A), cosine_distance(embedding, B))


# ---- helpers ----------------------------------------------------------------------------------

def seed_people(db_path):
    init_db(db_path)
    conn = connect(db_path)
    with conn:
        conn.execute("INSERT INTO persons (id, name, nim) VALUES (1, 'Ani', '2501'), (2, 'Budi', '2502')")
        for person_id, emb in ((1, A), (2, B)):
            conn.execute(
                "INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (?, ?, ?)",
                (person_id, MODEL, embedding_to_blob(emb)),
            )
    conn.close()


def open_session(db_path, name="Sesi 1"):
    conn = connect(db_path)
    with conn:
        session_id = conn.execute("INSERT INTO sessions (name) VALUES (?)", (name,)).lastrowid
    conn.close()
    return session_id


def close_session(db_path, session_id):
    conn = connect(db_path)
    with conn:
        conn.execute(
            "UPDATE sessions SET is_open = 0, ended_at = datetime('now', 'localtime') WHERE id = ?", (session_id,)
        )
    conn.close()


def rows(db_path, sql, *params):
    conn = connect(db_path)
    try:
        return [tuple(r) for r in conn.execute(sql, params).fetchall()]
    finally:
        conn.close()


def send(client, engine, faces):
    """Queue what the fake engine 'sees' in the next frame, then post a frame."""
    engine.queue.append(faces)
    response = client.post("/api/recognize", files={"frame": ("frame.jpg", b"jpeg-bytes", "image/jpeg")})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def client(start_app, db_path, fake_engine):
    seed_people(db_path)
    return start_app()


@pytest.fixture
def session(client, db_path):
    return open_session(db_path)


# ---- basic statuses ---------------------------------------------------------------------------

def test_no_session(client, fake_engine):
    body = send(client, fake_engine, [face(A)])
    assert body["status"] == "no_session"
    assert body["threshold"] == 0.30
    assert fake_engine.calls == 0  # no work is done without a session


def test_model_not_ready_returns_503(start_app, db_path, monkeypatch):
    seed_people(db_path)
    release = threading.Event()
    engine = FakeEngine()

    def slow_engine(settings):
        release.wait(timeout=5)
        return engine

    monkeypatch.setattr(recognize_module, "create_engine", slow_engine)
    client = start_app(wait=False)
    open_session(db_path)
    try:
        response = client.post("/api/recognize", files={"frame": ("f.jpg", b"x", "image/jpeg")})
        assert response.status_code == 503
        assert response.json() == {"detail": "model_not_ready"}
    finally:
        release.set()
    client.app.state.recognition.loader.join(timeout=5)
    assert send(client, engine, [])["status"] == "no_face"


def test_missing_frame_is_rejected(client, session):
    assert client.post("/api/recognize").status_code == 422


def test_no_face(client, fake_engine, session):
    body = send(client, fake_engine, [])
    assert body["status"] == "no_face"
    assert "name" not in body and "distance" not in body


def test_largest_face_is_used(client, fake_engine, session):
    body = send(client, fake_engine, [face(A, w=40, h=40), face(B, w=200, h=200)])
    assert body["status"] == "confirming"
    assert (body["name"], body["nim"]) == ("Budi", "2502")


def test_unknown_reports_distance_and_records_nothing(client, fake_engine, session, db_path):
    body = send(client, fake_engine, [face(FAR)])
    assert body["status"] == "unknown"
    assert body["distance"] == pytest.approx(nearest(FAR))
    assert body["distance"] > body["threshold"]
    assert "name" not in body and "count" not in body
    assert rows(db_path, "SELECT * FROM attendance") == []


def test_empty_gallery_is_unknown_without_distance_or_event(start_app, db_path, fake_engine):
    client = start_app()  # no people seeded
    open_session(db_path)
    for _ in range(4):
        body = send(client, fake_engine, [face(A)])
        assert body["status"] == "unknown" and "distance" not in body
    assert rows(db_path, "SELECT * FROM unknown_events") == []


@pytest.mark.parametrize("faces", [[], [face(FAR)], [face(A)]])
def test_every_response_has_latency_and_threshold(client, fake_engine, session, faces):
    body = send(client, fake_engine, faces)
    assert isinstance(body["latency_ms"], (int, float)) and body["latency_ms"] >= 0
    assert body["threshold"] == 0.30


# ---- multi-frame confirmation and recording ---------------------------------------------------

def test_three_frames_confirm_and_record_once(client, fake_engine, session, db_path):
    frames = [vec(1, 0.10), vec(1, 0.05), vec(1, 0.02)]
    bodies = [send(client, fake_engine, [face(f)]) for f in frames]

    assert [(b["status"], b["count"]) for b in bodies] == [("confirming", 1), ("confirming", 2), ("recognized", 3)]
    assert all((b["name"], b["nim"]) == ("Ani", "2501") for b in bodies)
    assert bodies[2]["recorded"] is True and "already_recorded" not in bodies[2]
    assert "recorded" not in bodies[0] and "recorded" not in bodies[1]

    fourth = send(client, fake_engine, [face(A)])
    assert fourth["status"] == "recognized" and fourth["count"] == 3
    assert fourth["already_recorded"] is True and "recorded" not in fourth

    recorded = rows(db_path, "SELECT session_id, person_id, distance FROM attendance")
    assert len(recorded) == 1
    assert recorded[0][:2] == (session, 1)
    assert recorded[0][2] == pytest.approx(cosine_distance(frames[2], A))  # distance of the confirming frame


def test_candidate_change_restarts_count(client, fake_engine, session):
    send(client, fake_engine, [face(A)])
    send(client, fake_engine, [face(A)])
    body = send(client, fake_engine, [face(B)])
    assert (body["status"], body["name"], body["count"]) == ("confirming", "Budi", 1)


@pytest.mark.parametrize("breaker", [[], [face(FAR)]], ids=["no_face", "unknown"])
def test_no_face_or_unknown_resets_count(client, fake_engine, session, db_path, breaker):
    send(client, fake_engine, [face(A)])
    send(client, fake_engine, [face(A)])
    send(client, fake_engine, breaker)
    body = send(client, fake_engine, [face(A)])
    assert body["count"] == 1
    assert rows(db_path, "SELECT * FROM attendance") == []


def test_once_per_session_but_again_in_a_new_session(client, fake_engine, db_path):
    first = open_session(db_path, "Sesi 1")
    for _ in range(3):
        send(client, fake_engine, [face(A)])
    close_session(db_path, first)
    second = open_session(db_path, "Sesi 2")

    bodies = [send(client, fake_engine, [face(A)]) for _ in range(3)]

    assert [b["count"] for b in bodies] == [1, 2, 3]  # counter restarted with the new session
    assert bodies[2]["recorded"] is True
    assert sorted(rows(db_path, "SELECT session_id, person_id FROM attendance")) == [(first, 1), (second, 1)]


def test_session_change_mid_confirmation_restarts_count(client, fake_engine, db_path):
    first = open_session(db_path, "Sesi 1")
    send(client, fake_engine, [face(A)])
    send(client, fake_engine, [face(A)])
    close_session(db_path, first)
    open_session(db_path, "Sesi 2")
    assert send(client, fake_engine, [face(A)])["count"] == 1


def test_no_session_frame_resets_count(client, fake_engine, db_path):
    first = open_session(db_path)
    send(client, fake_engine, [face(A)])
    send(client, fake_engine, [face(A)])
    close_session(db_path, first)
    assert send(client, fake_engine, [face(A)])["status"] == "no_session"
    open_session(db_path, "Sesi 2")
    assert send(client, fake_engine, [face(A)])["count"] == 1


# ---- unknown events ---------------------------------------------------------------------------

def test_one_unknown_event_per_run_with_smallest_distance(client, fake_engine, session, db_path):
    run = [vec(-1, -1), vec(-1, -3), vec(-1, -1)]
    for f in run:
        send(client, fake_engine, [face(f)])
    send(client, fake_engine, [face(FAR)])  # 4th and 5th unknown frames of the same run
    send(client, fake_engine, [face(FAR)])

    events = rows(db_path, "SELECT session_id, nearest_distance FROM unknown_events")
    assert len(events) == 1
    assert events[0][0] == session
    assert events[0][1] == pytest.approx(min(nearest(f) for f in run))


def test_no_face_ends_unknown_run_so_next_run_logs_again(client, fake_engine, session, db_path):
    for _ in range(3):
        send(client, fake_engine, [face(FAR)])
    send(client, fake_engine, [])
    for _ in range(3):
        send(client, fake_engine, [face(FAR)])
    assert len(rows(db_path, "SELECT * FROM unknown_events")) == 2


def test_recognised_member_breaks_unknown_run(client, fake_engine, session, db_path):
    for faces in ([face(FAR)], [face(FAR)], [face(A)], [face(FAR)], [face(FAR)]):
        send(client, fake_engine, faces)
    assert rows(db_path, "SELECT * FROM unknown_events") == []
    send(client, fake_engine, [face(FAR)])
    assert len(rows(db_path, "SELECT * FROM unknown_events")) == 1


def test_unknown_events_table_has_no_photo_column(client, db_path):
    columns = [r[1] for r in rows(db_path, "PRAGMA table_info(unknown_events)")]
    assert columns == ["id", "session_id", "timestamp", "nearest_distance"]


# ---- kiosk/today ------------------------------------------------------------------------------

def test_kiosk_today_without_session(client):
    body = client.get("/api/kiosk/today").json()
    assert body["session"] is None
    assert body["attendees"] == [] and body["members"] == []
    # The kiosk still needs the config (threshold, model) to render before a session is opened.
    assert body["config"] == {"model": "Facenet512", "detector": "opencv", "threshold": 0.30, "confirm_frames": 3}


def test_kiosk_today_members_lists_everyone_with_time_or_null(client, fake_engine, session):
    before = client.get("/api/kiosk/today").json()
    assert before["members"] == [{"name": "Ani", "time": None}, {"name": "Budi", "time": None}]

    for _ in range(3):
        send(client, fake_engine, [face(B)])
    after = client.get("/api/kiosk/today").json()

    assert [m["name"] for m in after["members"]] == ["Ani", "Budi"]  # registration order, not attendance order
    assert after["members"][0]["time"] is None
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", after["members"][1]["time"])
    assert all("nim" not in m for m in after["members"])  # the public page lists names only


def test_kiosk_today_members_only_count_the_open_session(client, fake_engine, db_path):
    first = open_session(db_path, "Sesi 1")
    for _ in range(3):
        send(client, fake_engine, [face(A)])
    close_session(db_path, first)
    open_session(db_path, "Sesi 2")

    members = client.get("/api/kiosk/today").json()["members"]

    assert members == [{"name": "Ani", "time": None}, {"name": "Budi", "time": None}]


# ---- face position (for the kiosk's box) ------------------------------------------------------

@pytest.mark.parametrize("faces", [[face(A)], [face(FAR)]], ids=["confirming", "unknown"])
def test_response_includes_face_area_when_a_face_is_found(client, fake_engine, session, faces):
    body = send(client, fake_engine, faces)
    assert body["area"] == {"x": 0, "y": 0, "w": 100, "h": 100}


def test_area_is_that_of_the_largest_face_and_absent_without_face(client, fake_engine, session):
    big = face(B, w=200, h=150)
    assert send(client, fake_engine, [face(A, w=40, h=40), big])["area"] == {"x": 0, "y": 0, "w": 200, "h": 150}
    assert "area" not in send(client, fake_engine, [])


def test_kiosk_today_lists_recorded_people(client, fake_engine, session):
    assert client.get("/api/kiosk/today").json()["attendees"] == []
    for _ in range(3):
        send(client, fake_engine, [face(A)])

    body = client.get("/api/kiosk/today").json()

    assert body["session"]["id"] == session and body["session"]["name"] == "Sesi 1"
    assert len(body["attendees"]) == 1
    attendee = body["attendees"][0]
    assert (attendee["name"], attendee["nim"]) == ("Ani", "2501")
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", attendee["time"])


# ---- temporary dev endpoint -------------------------------------------------------------------

def test_dev_open_session_is_disabled_without_dev_flag(client):
    assert client.post("/api/dev/open-session").status_code == 404


def test_dev_open_session_creates_one_session_only(client, db_path, monkeypatch):
    monkeypatch.setenv("DEV", "1")

    first = client.post("/api/dev/open-session").json()
    second = client.post("/api/dev/open-session", json={"name": "Lain"}).json()

    assert first["created"] is True and first["name"] == "Sesi Dev"
    assert second["created"] is False and second["id"] == first["id"]
    assert rows(db_path, "SELECT COUNT(*) FROM sessions WHERE is_open = 1") == [(1,)]


def test_dev_open_session_accepts_a_name(client, monkeypatch):
    monkeypatch.setenv("DEV", "1")
    assert client.post("/api/dev/open-session", json={"name": "Kecerdasan Buatan - Pertemuan 7"}).json()["name"] == (
        "Kecerdasan Buatan - Pertemuan 7"
    )
