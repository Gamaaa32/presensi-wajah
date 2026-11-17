"""Tests for scripts/register_from_folder.py and scripts/identify_one.py (engine is faked)."""

import numpy as np
import pytest

from app.db import blob_to_embedding, connect, embedding_to_blob, init_db, load_gallery, load_people
from scripts.identify_one import identify
from scripts.register_from_folder import import_folder, read_members

MODEL = "Facenet512"
DIM = 8


def vec(*values):
    out = np.zeros(DIM, dtype=np.float32)
    out[: len(values)] = values
    return out


def face(embedding, w=100, h=100):
    return {"embedding": embedding, "area": {"x": 0, "y": 0, "w": w, "h": h}, "confidence": 0.9}


class FakeEngine:
    """Returns pre-set faces keyed by file name; file contents are never read."""

    def __init__(self, faces_by_name):
        self.faces_by_name = faces_by_name
        self.seen = []

    def embed(self, image):
        name = image.name if hasattr(image, "name") else str(image)
        self.seen.append(name)
        return self.faces_by_name.get(name, [])


@pytest.fixture
def env(tmp_path):
    """tmp project root with an empty DB, an import folder skeleton and a faces dir."""
    db_path = tmp_path / "test.db"
    init_db(db_path)
    conn = connect(db_path)
    folder = tmp_path / "import"
    folder.mkdir()
    yield {"conn": conn, "root": tmp_path, "folder": folder, "faces_dir": tmp_path / "data" / "faces"}
    conn.close()


def write_members(folder, rows, header="nim,name"):
    lines = [header] + [f"{nim},{name}" for nim, name in rows]
    (folder / "members.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_photos(folder, nim, names):
    d = folder / nim
    d.mkdir(exist_ok=True)
    for n in names:
        (d / n).write_bytes(b"not-a-real-image")  # content is irrelevant to the fake engine


def run_import(env, engine, model=MODEL):
    return import_folder(env["folder"], engine, env["conn"], model, env["faces_dir"], env["root"])


def count(conn, sql, *params):
    return conn.execute(sql, params).fetchone()[0]


# ---- read_members -----------------------------------------------------------------------------

def test_read_members_handles_bom_blank_lines_and_leading_zeros(tmp_path):
    p = tmp_path / "members.csv"
    p.write_bytes("﻿nim,name\n0012345,Siti Aisyah\n\n , \n2501,Budi\n".encode("utf-8"))
    assert read_members(p) == [("0012345", "Siti Aisyah"), ("2501", "Budi")]


def test_read_members_requires_nim_and_name_columns(tmp_path):
    p = tmp_path / "members.csv"
    p.write_text("id,nama\n1,A\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_members(p)


# ---- register_from_folder ---------------------------------------------------------------------

def test_import_saves_valid_photos_embeddings_and_files(env):
    write_members(env["folder"], [("2501", "Ani"), ("2502", "Budi")])
    add_photos(env["folder"], "2501", ["a1.jpg", "a2.JPG"])
    add_photos(env["folder"], "2502", ["b1.png"])
    engine = FakeEngine({"a1.jpg": [face(vec(1))], "a2.JPG": [face(vec(1, 0.1))], "b1.png": [face(vec(0, 1))]})

    result = run_import(env, engine)

    assert [(r.nim, r.saved, len(r.skipped)) for r in result.reports] == [("2501", 2, 0), ("2502", 1, 0)]
    conn = env["conn"]
    assert count(conn, "SELECT COUNT(*) FROM persons") == 2
    assert count(conn, "SELECT COUNT(*) FROM face_embeddings WHERE model_name = ?", MODEL) == 3
    ani_id = conn.execute("SELECT id FROM persons WHERE nim = '2501'").fetchone()[0]
    assert (env["faces_dir"] / str(ani_id) / "a1.jpg").is_file()
    row = conn.execute("SELECT embedding, image_path FROM face_embeddings WHERE image_path LIKE '%a1.jpg'").fetchone()
    assert row["image_path"] == f"data/faces/{ani_id}/a1.jpg"  # relative, forward slashes
    assert np.array_equal(blob_to_embedding(row["embedding"]), vec(1))
    assert blob_to_embedding(row["embedding"]).dtype == np.float32


def test_photos_with_zero_or_many_faces_are_skipped_with_reason(env):
    write_members(env["folder"], [("2501", "Ani")])
    add_photos(env["folder"], "2501", ["ok.jpg", "none.jpg", "crowd.jpg"])
    engine = FakeEngine({"ok.jpg": [face(vec(1))], "crowd.jpg": [face(vec(1)), face(vec(0, 1))]})

    report = run_import(env, engine).reports[0]

    assert report.saved == 1
    reasons = dict(report.skipped)
    assert "tidak ada wajah" in reasons["none.jpg"]
    assert "2 wajah" in reasons["crowd.jpg"]
    assert count(env["conn"], "SELECT COUNT(*) FROM face_embeddings") == 1


def test_non_image_files_are_ignored(env):
    write_members(env["folder"], [("2501", "Ani")])
    add_photos(env["folder"], "2501", ["a.jpg", "notes.txt", "Thumbs.db"])
    engine = FakeEngine({"a.jpg": [face(vec(1))]})

    run_import(env, engine)

    assert engine.seen == ["a.jpg"]


def test_reimport_replaces_embeddings_of_same_model_only(env):
    write_members(env["folder"], [("2501", "Ani")])
    add_photos(env["folder"], "2501", ["a1.jpg", "a2.jpg"])
    engine = FakeEngine({"a1.jpg": [face(vec(1))], "a2.jpg": [face(vec(1, 1))]})
    run_import(env, engine)
    person_id = env["conn"].execute("SELECT id FROM persons").fetchone()[0]
    # an embedding of another model must survive a re-import of Facenet512
    env["conn"].execute(
        "INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (?, 'ArcFace', ?)",
        (person_id, embedding_to_blob(vec(5))),
    )
    env["conn"].commit()

    run_import(env, engine)

    assert count(env["conn"], "SELECT COUNT(*) FROM persons") == 1
    assert count(env["conn"], "SELECT COUNT(*) FROM face_embeddings WHERE model_name = ?", MODEL) == 2
    assert count(env["conn"], "SELECT COUNT(*) FROM face_embeddings WHERE model_name = 'ArcFace'") == 1


def test_reimport_with_no_valid_photo_keeps_old_embeddings(env):
    write_members(env["folder"], [("2501", "Ani")])
    add_photos(env["folder"], "2501", ["a1.jpg"])
    run_import(env, FakeEngine({"a1.jpg": [face(vec(1))]}))

    report = run_import(env, FakeEngine({})).reports[0]  # now no face is found anywhere

    assert report.saved == 0 and "dipertahankan" in report.note
    assert count(env["conn"], "SELECT COUNT(*) FROM face_embeddings") == 1


def test_member_without_folder_or_photos_gets_a_note(env):
    write_members(env["folder"], [("2501", "Ani"), ("2502", "Budi")])
    (env["folder"] / "2502").mkdir()  # exists but empty

    reports = run_import(env, FakeEngine({})).reports

    assert "tidak ditemukan" in reports[0].note
    assert "tidak ada file" in reports[1].note
    assert count(env["conn"], "SELECT COUNT(*) FROM persons") == 2  # persons are still created


def test_unlisted_folders_are_reported_and_not_imported(env):
    write_members(env["folder"], [("2501", "Ani")])
    add_photos(env["folder"], "9999", ["x.jpg"])
    engine = FakeEngine({"x.jpg": [face(vec(1))]})

    result = run_import(env, engine)

    assert result.unlisted_folders == ["9999"]
    assert engine.seen == []


def test_csv_name_change_updates_existing_person(env):
    write_members(env["folder"], [("2501", "Ani")])
    run_import(env, FakeEngine({}))
    write_members(env["folder"], [("2501", "Ani Lestari")])
    run_import(env, FakeEngine({}))

    assert count(env["conn"], "SELECT COUNT(*) FROM persons") == 1
    assert env["conn"].execute("SELECT name FROM persons").fetchone()[0] == "Ani Lestari"


def test_missing_members_csv_raises(env):
    with pytest.raises(FileNotFoundError):
        run_import(env, FakeEngine({}))


# ---- db helpers used by both scripts ----------------------------------------------------------

def test_load_gallery_returns_only_requested_model(env):
    conn = env["conn"]
    conn.execute("INSERT INTO persons (id, name, nim) VALUES (1, 'Ani', '2501')")
    for model, v in (("Facenet512", vec(1)), ("Facenet512", vec(0, 1)), ("ArcFace", vec(5))):
        conn.execute(
            "INSERT INTO face_embeddings (person_id, model_name, embedding) VALUES (1, ?, ?)",
            (model, embedding_to_blob(v)),
        )
    conn.commit()

    gallery = load_gallery(conn, "Facenet512")

    assert gallery.person_ids == [1]
    assert gallery.distances(vec(1))[1] == pytest.approx(0.0, abs=1e-6)
    assert load_gallery(conn, "Unknown-Model").is_empty
    assert load_people(conn) == {1: ("2501", "Ani")}


# ---- identify_one -----------------------------------------------------------------------------

@pytest.fixture
def gallery(env):
    write_members(env["folder"], [("2501", "Ani"), ("2502", "Budi")])
    add_photos(env["folder"], "2501", ["a1.jpg"])
    add_photos(env["folder"], "2502", ["b1.jpg"])
    run_import(env, FakeEngine({"a1.jpg": [face(vec(1, 0))], "b1.jpg": [face(vec(0, 1))]}))
    return load_gallery(env["conn"], MODEL)


def test_identify_match(gallery):
    engine = FakeEngine({"probe.jpg": [face(vec(1, 0.05))]})
    result = identify("probe.jpg", engine, gallery, "min", 0.30)
    assert result.status == "match"
    assert result.nearest_person_id == 1 and result.nearest_distance < 0.01
    assert [pid for pid, _ in result.ranking] == [1, 2]


def test_identify_unknown_still_reports_nearest(gallery):
    engine = FakeEngine({"probe.jpg": [face(vec(-1, -1))]})
    result = identify("probe.jpg", engine, gallery, "min", 0.30)
    assert result.status == "unknown"
    assert result.nearest_distance > 0.30
    assert result.nearest_person_id in (1, 2)


def test_identify_no_face(gallery):
    assert identify("probe.jpg", FakeEngine({}), gallery, "min", 0.30).status == "no_face"


def test_identify_uses_largest_face(gallery):
    engine = FakeEngine({"probe.jpg": [face(vec(1, 0), w=40, h=40), face(vec(0, 1), w=200, h=200)]})
    result = identify("probe.jpg", engine, gallery, "min", 0.30)
    assert result.faces_found == 2
    assert result.status == "match" and result.nearest_person_id == 2


def test_identify_empty_gallery(env):
    empty = load_gallery(env["conn"], MODEL)
    result = identify("probe.jpg", FakeEngine({"probe.jpg": [face(vec(1))]}), empty, "min", 0.30)
    assert result.status == "empty_gallery"
