"""Tests for scripts/reembed_gallery.py (engine is faked, files are dummies)."""

import sqlite3

import numpy as np
import pytest

from app.db import blob_to_embedding, connect, embedding_to_blob, init_db
from scripts.reembed_gallery import run

MODEL = "Facenet512"
DIM = 8


def vec(value):
    return np.full(DIM, value, dtype=np.float32)


def face(value, w=100, h=100):
    return {"embedding": vec(value), "area": {"x": 0, "y": 0, "w": w, "h": h}, "confidence": 0.9}


class FakeEngine:
    """Returns pre-set faces keyed by file name; file contents are never read."""

    def __init__(self, faces_by_name):
        self.faces_by_name = faces_by_name
        self.calls = []

    def embed(self, image, raise_errors=False):
        self.calls.append((image.name, raise_errors))
        return self.faces_by_name.get(image.name, [])


@pytest.fixture
def env(tmp_path):
    """DB with one person, two Facenet512 photos (old value 1.0) and one ArcFace photo."""
    db_path = tmp_path / "app.db"
    init_db(db_path)
    conn = connect(db_path)
    person_id = conn.execute("INSERT INTO persons (name, nim) VALUES ('A', '111')").lastrowid
    faces_dir = tmp_path / "data" / "faces" / str(person_id)
    faces_dir.mkdir(parents=True)
    for name, model in [("a.jpg", MODEL), ("b.jpg", MODEL), ("c.jpg", "ArcFace")]:
        (faces_dir / name).write_bytes(b"dummy")
        conn.execute(
            "INSERT INTO face_embeddings (person_id, model_name, embedding, image_path) VALUES (?, ?, ?, ?)",
            (person_id, model, embedding_to_blob(vec(1.0)), f"data/faces/{person_id}/{name}"),
        )
    conn.commit()
    yield {"conn": conn, "db": db_path, "root": tmp_path, "faces_dir": faces_dir}
    conn.close()


def snapshot(conn):
    rows = conn.execute("SELECT id, person_id, model_name, embedding, image_path, created_at FROM face_embeddings ORDER BY id")
    return [tuple(r) for r in rows]


def embeddings(conn, model):
    rows = conn.execute("SELECT embedding FROM face_embeddings WHERE model_name = ? ORDER BY id", (model,))
    return [blob_to_embedding(r["embedding"])[0] for r in rows]


def backups(env):
    return sorted(env["root"].glob("app-backup-*.db"))


def test_replaces_embeddings_and_keeps_rows(env):
    before = snapshot(env["conn"])
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, MODEL, env["db"], env["root"], dry_run=False) == 0
    after = snapshot(env["conn"])
    assert embeddings(env["conn"], MODEL) == [2.0, 3.0]
    assert embeddings(env["conn"], "ArcFace") == [1.0]  # other model untouched
    # everything except the embedding column stays the same
    assert [r[:3] + r[4:] for r in after] == [r[:3] + r[4:] for r in before]
    assert all(raise_errors for _, raise_errors in engine.calls)  # errors are never swallowed as "no face"


def test_uses_largest_face(env):
    engine = FakeEngine({"a.jpg": [face(5.0, w=50, h=50), face(2.0, w=120, h=120)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, MODEL, env["db"], env["root"], dry_run=False) == 0
    assert embeddings(env["conn"], MODEL) == [2.0, 3.0]


def test_no_face_leaves_db_untouched(env, capsys):
    before = snapshot(env["conn"])
    engine = FakeEngine({"a.jpg": [face(2.0)]})  # b.jpg: no face
    assert run(env["conn"], engine, MODEL, env["db"], env["root"], dry_run=False) == 1
    assert snapshot(env["conn"]) == before
    assert backups(env) == []
    assert "b.jpg: tidak ada wajah terdeteksi" in capsys.readouterr().out


def test_missing_file_leaves_db_untouched(env, capsys):
    before = snapshot(env["conn"])
    (env["faces_dir"] / "a.jpg").unlink()
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, MODEL, env["db"], env["root"], dry_run=False) == 1
    assert snapshot(env["conn"]) == before
    assert "a.jpg: file tidak ditemukan" in capsys.readouterr().out


def test_engine_error_stops_without_writing(env):
    class Broken(FakeEngine):
        def embed(self, image, raise_errors=False):
            raise RuntimeError("model failed")

    before = snapshot(env["conn"])
    with pytest.raises(RuntimeError):
        run(env["conn"], Broken({}), MODEL, env["db"], env["root"], dry_run=False)
    assert snapshot(env["conn"]) == before


def test_dry_run_writes_nothing(env):
    before = snapshot(env["conn"])
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, MODEL, env["db"], env["root"], dry_run=True) == 0
    assert snapshot(env["conn"]) == before
    assert backups(env) == []


def test_backup_holds_old_embeddings(env):
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, MODEL, env["db"], env["root"], dry_run=False) == 0
    [backup] = backups(env)
    old = sqlite3.connect(backup)
    old.row_factory = sqlite3.Row
    try:
        assert embeddings(old, MODEL) == [1.0, 1.0]
    finally:
        old.close()


def test_empty_gallery_returns_error(env):
    assert run(env["conn"], FakeEngine({}), "VGG-Face", env["db"], env["root"], dry_run=False) == 1
    assert backups(env) == []


# ---- --from-model (model change) ----------------------------------------------------------------

@pytest.fixture
def facenet_only(env):
    env["conn"].execute("DELETE FROM face_embeddings WHERE model_name = 'ArcFace'")
    env["conn"].commit()
    return env


def test_from_model_adds_rows_for_new_model(facenet_only):
    env = facenet_only
    before = snapshot(env["conn"])
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, "ArcFace", env["db"], env["root"], dry_run=False, from_model=MODEL) == 0
    after = snapshot(env["conn"])
    assert after[: len(before)] == before  # Facenet512 rows untouched
    new = after[len(before):]
    assert [r[2] for r in new] == ["ArcFace", "ArcFace"]
    assert [(r[1], r[4]) for r in new] == [(r[1], r[4]) for r in before]  # same person and photo
    assert embeddings(env["conn"], "ArcFace") == [2.0, 3.0]
    assert len(backups(env)) == 1


def test_from_model_refuses_when_target_has_embeddings(env, capsys):
    before = snapshot(env["conn"])  # env already holds one ArcFace row
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, "ArcFace", env["db"], env["root"], dry_run=False, from_model=MODEL) == 1
    assert snapshot(env["conn"]) == before
    assert engine.calls == []
    assert "sudah punya 1 embedding" in capsys.readouterr().out


def test_from_model_same_as_target_refused(facenet_only):
    env = facenet_only
    before = snapshot(env["conn"])
    assert run(env["conn"], FakeEngine({}), MODEL, env["db"], env["root"], dry_run=False, from_model=MODEL) == 1
    assert snapshot(env["conn"]) == before


def test_from_model_no_face_adds_nothing(facenet_only):
    env = facenet_only
    before = snapshot(env["conn"])
    engine = FakeEngine({"a.jpg": [face(2.0)]})
    assert run(env["conn"], engine, "ArcFace", env["db"], env["root"], dry_run=False, from_model=MODEL) == 1
    assert snapshot(env["conn"]) == before
    assert backups(env) == []


def test_from_model_dry_run_adds_nothing(facenet_only):
    env = facenet_only
    before = snapshot(env["conn"])
    engine = FakeEngine({"a.jpg": [face(2.0)], "b.jpg": [face(3.0)]})
    assert run(env["conn"], engine, "ArcFace", env["db"], env["root"], dry_run=True, from_model=MODEL) == 0
    assert snapshot(env["conn"]) == before
