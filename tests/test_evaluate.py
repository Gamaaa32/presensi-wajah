"""scripts/evaluate.py end to end with a fake engine and synthetic images (no real faces).

Each synthetic image is a plain PNG with a unique colour; the fake engine looks that colour up to
decide which "face" it sees, so every distance below is known in advance.
"""

import hashlib
import json
import math

import cv2
import numpy as np
import pandas as pd
import pytest

from app.db import connect, init_db
from scripts import evaluate

DIM = 8
A_NIM, B_NIM = "2501000001", "2501000002"


def vec(x, y):
    out = np.zeros(DIM, dtype=np.float32)
    out[:2] = (x, y)
    return out


def at_angle(cos_value):
    """Unit vector whose cosine distance to (1, 0) is 1 - cos_value."""
    return vec(cos_value, math.sqrt(1 - cos_value**2))


GALLERY_A, GALLERY_B = vec(1, 0), vec(0, 1)


def mirrored(v):
    return vec(v[1], v[0])


class FakeEngine:
    def __init__(self, table):
        self.table = table  # colour -> list of embeddings (one per detected face), or an exception
        self.calls = []

    def embed(self, image, raise_errors=False):
        assert raise_errors is True  # the evaluation must never swallow model errors
        self.calls.append(image.shape)
        found = self.table.get(tuple(int(c) for c in image[0, 0]), [])
        if isinstance(found, Exception):
            raise found
        return [{"embedding": e, "area": {"x": 0, "y": 0, "w": 10 + i, "h": 10 + i}, "confidence": 1.0} for i, e in enumerate(found)]


class Data:
    """A tiny project: database, gallery, eval folders and reports in tmp_path."""

    def __init__(self, root):
        self.root = root
        self.db = root / "app.db"
        self.faces = root / "faces"
        self.eval = root / "eval"
        self.reports = root / "reports"
        self.table = {}
        self.next_colour = 1
        init_db(self.db)
        conn = connect(self.db)
        with conn:
            conn.execute("INSERT INTO persons (id, name, nim) VALUES (1, 'Ani', ?), (2, 'Budi', ?)", (A_NIM, B_NIM))
        conn.close()

    def image(self, folder, name, faces, size=(120, 160)):
        colour = (self.next_colour % 250, self.next_colour // 250, 77)
        self.next_colour += 1
        folder.mkdir(parents=True, exist_ok=True)
        img = np.full((size[0], size[1], 3), colour, dtype=np.uint8)
        ok, buf = cv2.imencode(".png", img)
        assert ok
        (folder / name).write_bytes(buf.tobytes())
        self.table[colour] = faces
        return folder / name

    def run(self, engine=None, strategies=("min",), monkeypatch=None):
        engine = engine or FakeEngine(self.table)
        monkeypatch.setattr(evaluate, "create_engine", lambda model, detector: engine)
        evaluate.run("Facenet512", "opencv", list(strategies), self.eval, self.faces, self.reports, self.db)
        return engine


@pytest.fixture
def data(tmp_path):
    """The hand-computed scenario.

    known A:  d 0.105 to A (right)  |  d 0.205 to B (wrong member)
    known B:  d 0.055 to B (right)  |  no face
    unknown:  local d 0.305, local no face, lfw d 0.605
    """
    d = Data(tmp_path)
    d.image(d.faces / "1", "a.png", [GALLERY_A])
    d.image(d.faces / "2", "b.png", [GALLERY_B])
    d.image(d.eval / "known" / A_NIM, "a1.png", [at_angle(0.895)])
    d.image(d.eval / "known" / A_NIM, "a2.png", [mirrored(at_angle(0.795))])  # closer to B
    d.image(d.eval / "known" / B_NIM, "b1.png", [mirrored(at_angle(0.945))])
    d.image(d.eval / "known" / B_NIM, "b2.png", [])
    u1 = at_angle(0.695)
    d.image(d.eval / "unknown" / "local", "u1.png", [vec(u1[0], -u1[1])])
    d.image(d.eval / "unknown" / "local", "u2.png", [])
    u3 = at_angle(0.395)
    d.image(d.eval / "unknown" / "lfw", "u3.png", [vec(u3[0], -u3[1])])
    return d


def summary(data):
    return pd.read_csv(data.reports / "summary.csv")


# ---- the numbers, computed by hand ------------------------------------------------------------

def test_summary_matches_hand_computation(data, monkeypatch):
    data.run(monkeypatch=monkeypatch)
    row = summary(data).iloc[0]
    assert list(summary(data).columns) == evaluate.SUMMARY_COLUMNS  # exactly the PRD columns
    assert (row["model"], row["detector"], row["strategi"], row["n_known"], row["n_unknown"]) == ("Facenet512", "opencv", "min", 4, 3)
    # FRR is 0.25 from 0.21 on (the face-less probe); FAR goes 0 -> 1/3 between 0.30 and 0.31 -> crossing 3/4 of the way
    assert row["threshold_eer"] == pytest.approx(0.3075) and row["eer"] == pytest.approx(0.25)
    assert row["far"] == pytest.approx(1 / 3) and row["frr"] == pytest.approx(0.25)  # evaluated at 0.3075 itself
    assert (row["threshold_far_min"], row["far_min"], row["frr_at_far_min"]) == (0.21, 0.0, 0.25)
    assert row["latency_mean"] >= 0 and row["latency_sd"] >= 0
    # at 0.3075: correct 2 (a1, b1), wrong_id 1 (a2), unknown accepted 1 (u1), unknown rejected 2 (u2, u3)
    assert row["accuracy"] == pytest.approx(4 / 7)  # (2 correct + 2 rejected unknown) / 7 probes
    assert row["precision"] == pytest.approx(2 / 4)  # 2 correct / (2 + 1 wrong_id + 1 fa)
    assert row["recall"] == pytest.approx(2 / 4) and row["f1"] == pytest.approx(0.5)


def test_sweep_csv(data, monkeypatch):
    data.run(monkeypatch=monkeypatch)
    sweep = pd.read_csv(data.reports / "Facenet512_opencv_min.csv").set_index("threshold")
    assert len(sweep) == 101
    assert sweep.loc[0.0, "frr"] == 1.0 and sweep.loc[0.0, "far"] == 0.0
    assert sweep.loc[0.15, "frr"] == 0.5 and sweep.loc[0.15, "wrong_id"] == 0
    assert sweep.loc[0.25, "wrong_id"] == 1 and sweep.loc[0.25, "correct"] == 2 and sweep.loc[0.25, "fr"] == 1
    assert sweep.loc[0.31, "far_local"] == 0.5 and sweep.loc[0.31, "far_lfw"] == 0.0
    assert sweep.loc[1.0, "far"] == pytest.approx(2 / 3)  # the face-less unknown probe is never accepted
    assert math.isnan(sweep.loc[0.0, "precision"]) and sweep.loc[0.0, "recall"] == 0.0  # nothing accepted yet
    assert sweep.loc[0.25, "precision"] == pytest.approx(2 / 3) and sweep.loc[0.25, "accuracy"] == pytest.approx(5 / 7)


def test_confusion_matrix_at_eer(data, monkeypatch):
    data.run(monkeypatch=monkeypatch)
    matrix = pd.read_csv(data.reports / "Facenet512_opencv_min_confusion.csv", index_col=0)
    assert list(matrix.columns) == [A_NIM, B_NIM, evaluate.REJECTED]
    assert matrix.loc[A_NIM].tolist() == [1, 1, 0]   # a2 accepted as B: wrong identity
    assert matrix.loc[B_NIM].tolist() == [0, 1, 1]   # b2 had no face
    assert matrix.loc["unknown"].tolist() == [1, 0, 2]


def test_info_and_chart(data, monkeypatch):
    data.run(monkeypatch=monkeypatch)
    info = json.loads((data.reports / "Facenet512_opencv_min_info.json").read_text(encoding="utf-8"))
    assert info["no_face"] == {"known": 1, "unknown": 1}
    assert info["photos"]["known/" + A_NIM] == 2 and info["photos"]["unknown/local"] == 2
    assert info["wrong_id_at_eer"] == 1 and info["probe_width"] == 640
    assert any("galeri 1 foto" in w for w in info["warnings"]) and any("imsfd" in w for w in info["warnings"])
    assert (data.reports / "Facenet512_opencv_min.png").stat().st_size > 1000
    scores = pd.read_csv(data.reports / "cache" / "Facenet512_opencv_min_scores.csv")
    assert len(scores) == 7  # per-photo file names stay in the (git-ignored) cache folder


def test_both_strategies_and_rows_are_replaced_not_duplicated(data, monkeypatch):
    data.image(data.faces / "1", "a_far.png", [vec(-1, 0)])  # second gallery photo of A, far away: top3 differs
    data.run(strategies=("min", "top3"), monkeypatch=monkeypatch)
    data.run(strategies=("min", "top3"), monkeypatch=monkeypatch)
    table = summary(data)
    assert table["strategi"].tolist() == ["min", "top3"]
    assert table.loc[0, "eer"] != table.loc[1, "eer"] or table.loc[0, "threshold_eer"] != table.loc[1, "threshold_eer"]
    evaluate.update_summary(data.reports, [{**table.iloc[0].to_dict(), "model": "ArcFace"}])
    data.run(strategies=("min",), monkeypatch=monkeypatch)
    assert sorted(zip(summary(data)["model"], summary(data)["strategi"])) == [("ArcFace", "min"), ("Facenet512", "min"), ("Facenet512", "top3")]


def test_no_crossing_gives_empty_eer_and_no_confusion_file(tmp_path, monkeypatch):
    d = Data(tmp_path)
    d.image(d.faces / "1", "a.png", [GALLERY_A])
    d.image(d.faces / "2", "b.png", [GALLERY_B])
    d.image(d.eval / "known" / A_NIM, "a1.png", [])  # nobody is ever recognised
    d.image(d.eval / "known" / B_NIM, "b1.png", [])
    d.image(d.eval / "unknown" / "local", "u1.png", [vec(-1, -1)])  # far from both
    (d.reports).mkdir()
    (d.reports / "Facenet512_opencv_min_confusion.csv").write_text("stale", encoding="utf-8")
    d.run(monkeypatch=monkeypatch)
    row = summary(d).iloc[0]
    assert math.isnan(row["eer"]) and math.isnan(row["threshold_eer"]) and math.isnan(row["far"])
    assert not (d.reports / "Facenet512_opencv_min_confusion.csv").exists()


# ---- cache and latency ------------------------------------------------------------------------

def test_second_run_uses_the_cache_and_gives_the_same_latency(data, monkeypatch):
    first = data.run(monkeypatch=monkeypatch)
    assert len(first.calls) == 9 + 1  # 9 photos + 1 warm-up
    before = summary(data).iloc[0]

    def no_engine(model, detector):
        raise AssertionError("the model must not be loaded when everything is cached")

    monkeypatch.setattr(evaluate, "create_engine", no_engine)
    evaluate.run("Facenet512", "opencv", ["min"], data.eval, data.faces, data.reports, data.db)
    after = summary(data).iloc[0]
    assert after["latency_mean"] == pytest.approx(before["latency_mean"], abs=1e-3)  # extraction time comes from the cache
    assert after["eer"] == before["eer"]


def test_changed_photo_is_the_only_one_recomputed(data, monkeypatch):
    data.run(monkeypatch=monkeypatch)
    data.image(data.eval / "known" / A_NIM, "a1.png", [at_angle(0.895)])  # same name, new content
    second = data.run(monkeypatch=monkeypatch)
    assert len(second.calls) == 1 + 1  # that photo + warm-up


def test_cache_from_another_deepface_version_is_ignored(data, monkeypatch):
    data.run(monkeypatch=monkeypatch)
    monkeypatch.setattr(evaluate, "_deepface_version", lambda: "9.9.9")
    assert len(data.run(monkeypatch=monkeypatch).calls) == 10


def test_probe_is_scaled_to_640_but_gallery_and_small_probes_are_not(data, monkeypatch):
    data.image(data.faces / "1", "big_gallery.png", [GALLERY_A], size=(720, 1280))
    data.image(data.eval / "known" / A_NIM, "big_probe.png", [at_angle(0.9)], size=(720, 1280))
    data.image(data.eval / "unknown" / "lfw", "small.png", [], size=(250, 250))
    shapes = data.run(monkeypatch=monkeypatch).calls
    assert (720, 1280, 3) in shapes  # gallery: original size
    assert (360, 640, 3) in shapes   # probe: 640 wide, aspect kept
    assert (250, 250, 3) in shapes   # small probe: not enlarged


def test_multiple_faces_use_the_largest(data, monkeypatch):
    # the fake engine gives the later face a larger box; put the matching face last
    data.image(data.eval / "known" / A_NIM, "two.png", [vec(-1, 0), at_angle(0.99)])
    data.run(monkeypatch=monkeypatch)
    scores = pd.read_csv(data.reports / "cache" / "Facenet512_opencv_min_scores.csv").set_index("file")
    row = scores[scores.index.str.endswith("two.png")].iloc[0]
    assert row["nearest"] == int(A_NIM) and row["distance"] == pytest.approx(0.01, abs=1e-4)


# ---- the script refuses data that would give misleading numbers -------------------------------

def assert_refused(data, monkeypatch, fragment):
    with pytest.raises(evaluate.EvaluationError) as error:
        data.run(monkeypatch=monkeypatch)
    assert any(fragment in p for p in error.value.problems), error.value.problems
    assert not (data.reports / "summary.csv").exists()


def test_refuses_a_probe_that_is_also_in_the_gallery(data, monkeypatch):
    (data.eval / "known" / A_NIM / "copy.png").write_bytes((data.faces / "1" / "a.png").read_bytes())
    assert_refused(data, monkeypatch, "lebih dari sekali")


def test_refuses_the_same_photo_as_known_and_unknown(data, monkeypatch):
    (data.eval / "unknown" / "lfw" / "copy.png").write_bytes((data.eval / "known" / A_NIM / "a1.png").read_bytes())
    assert_refused(data, monkeypatch, "lebih dari sekali")


def test_refuses_unregistered_nim(data, monkeypatch):
    data.image(data.eval / "known" / "9999999", "x.png", [])
    assert_refused(data, monkeypatch, "9999999")


def test_refuses_member_without_probes(data, monkeypatch):
    for f in (data.eval / "known" / B_NIM).iterdir():
        f.unlink()
    assert_refused(data, monkeypatch, B_NIM)


def test_refuses_member_without_gallery(data, monkeypatch):
    (data.faces / "2" / "b.png").unlink()
    assert_refused(data, monkeypatch, "galeri")


def test_refuses_no_unknown_probes(data, monkeypatch):
    for source in ("local", "lfw"):
        for f in (data.eval / "unknown" / source).iterdir():
            f.unlink()
    assert_refused(data, monkeypatch, "unknown")


def test_refuses_unreadable_image(data, monkeypatch):
    (data.eval / "unknown" / "lfw" / "broken.jpg").write_bytes(b"not an image")
    assert_refused(data, monkeypatch, "broken.jpg")


def test_refuses_files_loose_in_the_unknown_folder(data, monkeypatch):
    data.image(data.eval / "unknown", "loose.png", [])
    assert_refused(data, monkeypatch, "langsung")


def test_other_file_types_are_reported(data, monkeypatch):
    (data.eval / "known" / A_NIM / "IMG_0001.HEIC").write_bytes(b"x")
    data.run(monkeypatch=monkeypatch)
    info = json.loads((data.reports / "Facenet512_opencv_min_info.json").read_text(encoding="utf-8"))
    assert any(".heic" in w for w in info["warnings"])


def test_model_error_stops_the_run_and_writes_no_results(data, monkeypatch):
    colour = next(iter(data.table))
    data.table[colour] = RuntimeError("model broke")
    with pytest.raises(RuntimeError):
        data.run(monkeypatch=monkeypatch)
    assert not (data.reports / "summary.csv").exists()


def test_database_is_not_modified(data, monkeypatch):
    before = hashlib.sha256(data.db.read_bytes()).hexdigest()
    data.run(monkeypatch=monkeypatch)
    assert hashlib.sha256(data.db.read_bytes()).hexdigest() == before


def test_main_reports_problems_with_exit_code_1(data, monkeypatch, capsys):
    (data.faces / "2" / "b.png").unlink()
    monkeypatch.setattr(evaluate, "create_engine", lambda m, d: FakeEngine(data.table))
    code = evaluate.main(["--eval", str(data.eval), "--faces", str(data.faces), "--reports", str(data.reports), "--db", str(data.db)])
    assert code == 1 and "tidak dijalankan" in capsys.readouterr().err


def test_main_runs_both_strategies_by_default(data, monkeypatch):
    monkeypatch.setattr(evaluate, "create_engine", lambda m, d: FakeEngine(data.table))
    code = evaluate.main(["--model", "Facenet512", "--detector", "opencv", "--eval", str(data.eval), "--faces", str(data.faces),
                          "--reports", str(data.reports), "--db", str(data.db)])
    assert code == 0 and summary(data)["strategi"].tolist() == ["min", "top3"]


def test_far_and_frr_are_computed_at_the_interpolated_threshold_not_a_grid_point(tmp_path, monkeypatch):
    d = Data(tmp_path)
    d.image(d.faces / "1", "a.png", [GALLERY_A])
    d.image(d.faces / "2", "b.png", [GALLERY_B])
    d.image(d.eval / "known" / A_NIM, "a1.png", [at_angle(0.895)])
    d.image(d.eval / "known" / A_NIM, "a2.png", [mirrored(at_angle(0.795))])
    d.image(d.eval / "known" / B_NIM, "b1.png", [mirrored(at_angle(0.945))])
    d.image(d.eval / "known" / B_NIM, "b2.png", [])
    for folder, name, cos_value in (("local", "u1.png", 0.6995), ("lfw", "u3.png", 0.6905)):  # d 0.3005 and 0.3095
        u = at_angle(cos_value)
        d.image(d.eval / "unknown" / folder, name, [vec(u[0], -u[1])])
    d.image(d.eval / "unknown" / "local", "u2.png", [])
    d.run(monkeypatch=monkeypatch)
    row = summary(d).iloc[0]
    # FAR 0 -> 2/3 between 0.30 and 0.31, FRR 0.25: crossing at 0.30 + 0.01 * 0.25 / (2/3) = 0.30375
    assert row["threshold_eer"] == pytest.approx(0.30375)
    # at 0.30375 only the 0.3005 probe is accepted (FAR 1/3); the grid points around it would say 0 or 2/3
    assert row["far"] == pytest.approx(1 / 3) and row["frr"] == pytest.approx(0.25)
