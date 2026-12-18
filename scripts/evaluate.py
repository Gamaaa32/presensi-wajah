"""Evaluate one model + detector on data/eval/ and write the results to reports/ (PRD section 7 F5).

Usage (Windows: .venv/Scripts/python, macOS: .venv/bin/python): python scripts/evaluate.py --model Facenet512 --detector opencv [--strategy min top3]

  gallery          data/faces/<person_id>/*      (the members' registered photos)
  known probes     data/eval/known/<nim>/*       (other photos of the members)
  unknown probes   data/eval/unknown/<source>/*  (other people: local, lfw, imsfd)

Method (see app/metrics.py and README):
  - accepted only if distance < threshold; a probe without a detected face counts as rejected;
  - probes wider than 640 px are scaled down to 640 px like a kiosk frame (never scaled up);
  - the largest face is used, like the running system;
  - latency per probe = face extraction + matching, measured when the embedding is computed.

Every number written here comes from the photos; nothing is typed in by hand. The script refuses to
run when the data is incomplete or a photo appears both in the gallery and among the probes.
"""

import argparse
import datetime
import hashlib
import json
import math
import platform
import sqlite3
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app import metrics  # noqa: E402
from app.config import get_settings, project_relative  # noqa: E402
from app.face.engine import largest_face  # noqa: E402
from app.face.matcher import STRATEGIES, Gallery, decide  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PROBE_WIDTH = 640
MIN_GALLERY = 15
MIN_KNOWN = 10
EXPECTED_SOURCES = ("local", "lfw", "imsfd")
CACHE_VERSION = 1
REJECTED = "ditolak"
UNKNOWN_LABEL = "unknown"
SUMMARY_COLUMNS = [
    "model", "detector", "strategi", "n_known", "n_unknown", "threshold_eer", "eer", "far", "frr",
    "threshold_far_min", "far_min", "frr_at_far_min", "latency_mean", "latency_sd",
    # added after the PRD (developer, 17 Dec 2026): open-set accuracy/precision/recall/F1 at threshold_eer
    "accuracy", "precision", "recall", "f1",
]
FAR_COLOR, FRR_COLOR = "#1572C4", "#B35A00"  # validated for colour-blind separation; lines also differ in style


class EvaluationError(Exception):
    def __init__(self, problems: list[str]):
        super().__init__("\n".join(problems))
        self.problems = problems


@dataclass
class Photo:
    path: Path
    role: str  # "gallery" | "known" | "unknown"
    label: str  # NIM for gallery/known, source folder name for unknown
    sha: str

    @property
    def cache_key(self) -> str:
        # probes are scaled to 640 px, gallery photos are not, so the same file gives different embeddings
        return f"{'gallery' if self.role == 'gallery' else 'probe'}:{self.sha}"


@dataclass
class Extracted:
    embedding: np.ndarray | None  # largest face; None if no face was detected
    n_faces: int
    seconds: float  # extraction time


def create_engine(model: str, detector: str):
    """Build the real FaceEngine (tests replace this)."""
    from app.face.engine import FaceEngine  # imported lazily: TensorFlow takes seconds

    return FaceEngine(model, detector)


# ---- data -------------------------------------------------------------------------------------

def read_members(db_path: Path) -> dict[str, int]:
    """NIM -> person_id, read-only (the evaluation never writes to the database)."""
    if not db_path.is_file():
        raise EvaluationError([f"Database tidak ditemukan: {db_path}"])
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        return {nim: pid for pid, nim in conn.execute("SELECT id, nim FROM persons ORDER BY id")}
    finally:
        conn.close()


def _images(folder: Path, recursive: bool, skipped: Counter) -> list[Path]:
    files = sorted(p for p in (folder.rglob("*") if recursive else folder.iterdir()) if p.is_file())
    for p in files:
        if p.suffix.lower() not in IMAGE_SUFFIXES:
            skipped[p.suffix.lower() or "(tanpa ekstensi)"] += 1
    return [p for p in files if p.suffix.lower() in IMAGE_SUFFIXES]


def collect(eval_dir: Path, faces_dir: Path, members: dict[str, int]) -> tuple[list[Photo], list[str]]:
    """Find every photo, check that the data can give honest numbers, and return (photos, warnings)."""
    problems: list[str] = []
    warnings: list[str] = []
    skipped: Counter = Counter()
    nim_of = {pid: nim for nim, pid in members.items()}
    found: list[tuple[Path, str, str]] = []

    for folder in sorted(p for p in faces_dir.iterdir() if p.is_dir()) if faces_dir.is_dir() else []:
        pid = int(folder.name) if folder.name.isdigit() else None
        if pid not in nim_of:
            warnings.append(f"Folder galeri {folder.name} bukan anggota terdaftar, diabaikan.")
            continue
        found += [(p, "gallery", nim_of[pid]) for p in _images(folder, False, skipped)]

    known_dir, unknown_dir = eval_dir / "known", eval_dir / "unknown"
    for folder in sorted(p for p in known_dir.iterdir() if p.is_dir()) if known_dir.is_dir() else []:
        if folder.name not in members:
            problems.append(f"data/eval/known/{folder.name}: NIM ini tidak terdaftar sebagai anggota.")
            continue
        found += [(p, "known", folder.name) for p in _images(folder, True, skipped)]
    if unknown_dir.is_dir():
        loose = [p.name for p in unknown_dir.iterdir() if p.is_file()]
        if loose:
            problems.append(f"{len(loose)} file langsung di data/eval/unknown/; pindahkan ke subfolder sumber ({', '.join(EXPECTED_SOURCES)}).")
        for folder in sorted(p for p in unknown_dir.iterdir() if p.is_dir()):
            found += [(p, "unknown", folder.name) for p in _images(folder, True, skipped)]

    per = Counter((role, label) for _, role, label in found)
    for nim in members:
        if per[("gallery", nim)] == 0:
            problems.append(f"Anggota {nim} tidak punya foto galeri di {faces_dir.name}/.")
        elif per[("gallery", nim)] < MIN_GALLERY:
            warnings.append(f"Anggota {nim}: galeri {per[('gallery', nim)]} foto (PRD: 15–20).")
        if per[("known", nim)] == 0:
            problems.append(f"Anggota {nim} tidak punya probe di data/eval/known/{nim}/.")
        elif per[("known", nim)] < MIN_KNOWN:
            warnings.append(f"Anggota {nim}: probe {per[('known', nim)]} foto (PRD: minimal {MIN_KNOWN}).")
    sources = {label for _, role, label in found if role == "unknown"}
    if not sources:
        problems.append("Tidak ada probe unknown di data/eval/unknown/<sumber>/.")
    for source in EXPECTED_SOURCES:
        if sources and source not in sources:
            warnings.append(f"Sumber unknown '{source}' kosong atau tidak ada.")
    for suffix, n in sorted(skipped.items()):
        warnings.append(f"{n} file {suffix} dilewati (hanya .jpg, .jpeg, .png yang dipakai).")

    photos: list[Photo] = []
    for path, role, label in found:
        data = path.read_bytes()
        if cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) is None:
            problems.append(f"Tidak bisa dibaca sebagai gambar: {project_relative(path)}")
            continue
        photos.append(Photo(path, role, label, hashlib.sha256(data).hexdigest()))

    by_sha: dict[str, list[Photo]] = defaultdict(list)
    for photo in photos:
        by_sha[photo.sha].append(photo)
    for same in by_sha.values():
        if len(same) < 2:
            continue
        names = ", ".join(project_relative(p.path) for p in same)
        if any(p.role != "gallery" for p in same):  # a probe repeated, or also in the gallery: inflates results
            problems.append(f"File yang sama dipakai lebih dari sekali: {names}")
        else:
            warnings.append(f"Foto galeri kembar: {names}")

    if problems:
        raise EvaluationError(problems)
    return photos, warnings


# ---- embeddings (cached) ----------------------------------------------------------------------

def _deepface_version() -> str:
    try:
        return metadata.version("deepface")
    except metadata.PackageNotFoundError:
        return "unknown"


def _cache_meta() -> str:
    return json.dumps({"version": CACHE_VERSION, "deepface": _deepface_version(), "probe_width": PROBE_WIDTH}, sort_keys=True)


def load_cache(path: Path) -> dict[str, Extracted]:
    if not path.is_file():
        return {}
    with np.load(path, allow_pickle=False) as data:
        if str(data["meta"]) != _cache_meta():
            return {}  # computed by another DeepFace version or method: do not reuse
        return {
            key: Extracted(emb.copy() if has else None, int(n), float(s))
            for key, emb, has, n, s in zip(data["keys"], data["embeddings"], data["has_face"], data["n_faces"], data["seconds"])
        }


def save_cache(path: Path, entries: dict[str, Extracted]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dims = {e.embedding.shape[0] for e in entries.values() if e.embedding is not None}
    dim = dims.pop() if len(dims) == 1 else 1
    keys = sorted(entries)
    temporary = path.with_name(path.stem + ".tmp.npz")
    np.savez(
        temporary,
        meta=np.array(_cache_meta()),
        keys=np.array(keys, dtype=str),
        embeddings=np.array([entries[k].embedding if entries[k].embedding is not None else np.zeros(dim, np.float32) for k in keys], dtype=np.float32).reshape(len(keys), dim),
        has_face=np.array([entries[k].embedding is not None for k in keys], dtype=bool),
        n_faces=np.array([entries[k].n_faces for k in keys], dtype=int),
        seconds=np.array([entries[k].seconds for k in keys], dtype=float),
    )
    temporary.replace(path)


def prepare(path: Path, role: str) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    if role != "gallery" and width > PROBE_WIDTH:  # like a kiosk frame; never enlarged
        image = cv2.resize(image, (PROBE_WIDTH, round(height * PROBE_WIDTH / width)), interpolation=cv2.INTER_AREA)
    return image


def extract_all(photos: list[Photo], model: str, detector: str, cache_path: Path) -> tuple[dict[str, Extracted], int]:
    """Embedding of the largest face for every photo. Returns (entries, how many were computed now)."""
    cached = load_cache(cache_path)
    todo = {p.cache_key: p for p in photos if p.cache_key not in cached}
    entries = {p.cache_key: cached[p.cache_key] for p in photos if p.cache_key in cached}
    if not todo:
        return entries, 0

    print(f"Menghitung embedding {len(todo)} foto ({len(entries)} dari cache)...")
    engine = create_engine(model, detector)
    try:
        first = next(iter(todo.values()))
        engine.embed(prepare(first.path, first.role), raise_errors=True)  # warm-up, not measured
        for i, (key, photo) in enumerate(todo.items(), start=1):
            image = prepare(photo.path, photo.role)
            started = perf_counter()
            faces = engine.embed(image, raise_errors=True)
            seconds = perf_counter() - started
            face = largest_face(faces)
            entries[key] = Extracted(face["embedding"] if face else None, len(faces), seconds)
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}")
    finally:
        save_cache(cache_path, {k: v for k, v in entries.items()})  # keep finished work even if a later photo fails
    return entries, len(todo)


# ---- matching and metrics ---------------------------------------------------------------------

@dataclass
class Score:
    photo: Photo
    distance: float  # inf without a face
    nearest: str | None  # NIM of the nearest member
    seconds: float  # extraction + matching


def score_probes(photos, entries, strategy, members) -> tuple[list[Score], dict[str, int]]:
    nim_of = {pid: nim for nim, pid in members.items()}
    gallery = Gallery()
    used = Counter()
    for photo in photos:
        if photo.role == "gallery" and entries[photo.cache_key].embedding is not None:
            gallery.add(members[photo.label], entries[photo.cache_key].embedding)
            used[photo.label] += 1

    scores = []
    for photo in photos:
        if photo.role == "gallery":
            continue
        entry = entries[photo.cache_key]
        if entry.embedding is None:
            scores.append(Score(photo, math.inf, None, entry.seconds))
            continue
        started = perf_counter()
        person_id, distance = decide(gallery.distances(entry.embedding, strategy), math.inf)
        matching = perf_counter() - started
        if person_id is None:  # empty gallery
            scores.append(Score(photo, math.inf, None, entry.seconds + matching))
        else:
            scores.append(Score(photo, float(distance), nim_of[person_id], entry.seconds + matching))
    return scores, dict(used)


def _fmt(value: float) -> str:
    return "—" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.4f}"


def evaluate_strategy(photos, entries, strategy, members, model, detector, reports, base_info) -> dict:
    config = f"{model}_{detector}_{strategy}"
    scores, used = score_probes(photos, entries, strategy, members)
    known = [s for s in scores if s.photo.role == "known"]
    unknown = [s for s in scores if s.photo.role == "unknown"]
    known_d = np.array([s.distance for s in known])
    correct = np.array([s.nearest == s.photo.label for s in known])
    unknown_d = np.array([s.distance for s in unknown])

    grid = metrics.threshold_grid()
    rates = metrics.sweep(grid, known_d, correct, unknown_d)
    far = np.array([r.far for r in rates])
    frr = np.array([r.frr for r in rates])
    eer = metrics.equal_error_rate(grid, far, frr)
    at_eer = metrics.rates_at(eer.threshold, known_d, correct, unknown_d) if not math.isnan(eer.threshold) else None
    i_min = metrics.lowest_far_index(grid, far, frr)
    scores_at = metrics.classification_sweep(rates, len(known), len(unknown))
    at_eer_scores = metrics.classification(at_eer, len(known), len(unknown)) if at_eer else None
    latencies = np.array([s.seconds for s in scores])

    # ---- per-configuration sweep CSV
    table = pd.DataFrame({
        "threshold": grid, "far": far, "frr": frr,
        "fa": [r.fa for r in rates], "fr": [r.fr for r in rates],
        "wrong_id": [r.wrong_id for r in rates], "correct": [r.correct for r in rates],
        "accuracy": [c.accuracy for c in scores_at], "precision": [c.precision for c in scores_at],
        "recall": [c.recall for c in scores_at], "f1": [c.f1 for c in scores_at],
    })
    table.insert(0, "n_unknown", len(unknown))
    table.insert(0, "n_known", len(known))
    for source in sorted({s.photo.label for s in unknown}):
        d = np.array([s.distance for s in unknown if s.photo.label == source])
        table[f"far_{source}"] = [float((d < t).mean()) for t in grid]
    table.to_csv(reports / f"{config}.csv", index=False)

    # ---- confusion matrix at the EER threshold
    confusion_path = reports / f"{config}_confusion.csv"
    if at_eer is not None:
        nims = sorted(members)
        actual = [s.photo.label for s in known] + [UNKNOWN_LABEL] * len(unknown)
        predicted = [s.nearest if s.distance < eer.threshold else REJECTED for s in known + unknown]
        matrix = metrics.confusion_matrix(actual, predicted, rows=nims + [UNKNOWN_LABEL], columns=nims + [REJECTED])
        frame = pd.DataFrame(matrix, index=nims + [UNKNOWN_LABEL], columns=nims + [REJECTED])
        frame.index.name = f"asli \\ prediksi (threshold {eer.threshold:.4f})"
        frame.to_csv(confusion_path)
    elif confusion_path.exists():
        confusion_path.unlink()  # an old matrix must not survive next to new numbers

    _plot(grid, far, frr, eer, f"{model} + {detector} · strategi {strategy}", reports / f"{config}.png")

    # ---- per-probe distances (personal file names) stay out of Git, in reports/cache/
    pd.DataFrame({
        "file": [project_relative(s.photo.path) for s in scores], "role": [s.photo.role for s in scores],
        "label": [s.photo.label for s in scores], "nearest": [s.nearest for s in scores],
        "distance": [s.distance for s in scores], "seconds": [s.seconds for s in scores],
    }).to_csv(reports / "cache" / f"{config}_scores.csv", index=False)

    row = {
        "model": model, "detector": detector, "strategi": strategy,
        "n_known": len(known), "n_unknown": len(unknown),
        "threshold_eer": eer.threshold, "eer": eer.eer,
        "far": at_eer.far if at_eer else math.nan, "frr": at_eer.frr if at_eer else math.nan,
        "threshold_far_min": float(grid[i_min]), "far_min": float(far[i_min]), "frr_at_far_min": float(frr[i_min]),
        "latency_mean": float(latencies.mean()),
        "latency_sd": float(latencies.std(ddof=1)) if latencies.size > 1 else math.nan,
        **(at_eer_scores._asdict() if at_eer_scores else dict.fromkeys(metrics.Classification._fields, math.nan)),
    }
    info = dict(base_info)
    info.update({
        "strategy": strategy,
        "gallery_used": used,
        "no_face": {"known": int(np.isinf(known_d).sum()), "unknown": int(np.isinf(unknown_d).sum())},
        "wrong_id_at_eer": at_eer.wrong_id if at_eer else None,
        "latency_seconds": {
            role: {"mean": float(np.mean(v)), "n": len(v)}
            for role, v in (("known", [s.seconds for s in known]), ("unknown", [s.seconds for s in unknown]))
        },
        "summary": row,
    })
    if at_eer is None:
        info["warnings"] = info["warnings"] + ["FAR dan FRR tidak berpotongan pada threshold 0,00–1,00: EER tidak didefinisikan."]
    (reports / f"{config}_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return row


def _plot(grid, far, frr, eer, title, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    ax.plot(grid, far, color=FAR_COLOR, linewidth=2, label="FAR (orang lain diterima)")
    ax.plot(grid, frr, color=FRR_COLOR, linewidth=2, linestyle="--", label="FRR (anggota ditolak)")
    if not math.isnan(eer.threshold):
        ax.axvline(eer.threshold, color="#5F6B7A", linewidth=1, linestyle=":")
        ax.annotate(f"EER {eer.eer:.4f}\nthreshold {eer.threshold:.4f}", xy=(eer.threshold, eer.eer),
                    xytext=(8, 10), textcoords="offset points", fontsize=8, color="#1B2430")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Threshold (jarak cosine)")
    ax.set_ylabel("Tingkat kesalahan")
    ax.set_title(title, fontsize=10, loc="left", color="#1B2430")
    ax.grid(color="#E3E6EA", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def update_summary(reports: Path, rows: list[dict]) -> pd.DataFrame:
    """Add/replace the rows of this run in summary.csv (one row per model + detector + strategy)."""
    path = reports / "summary.csv"
    new = pd.DataFrame(rows, columns=SUMMARY_COLUMNS)
    if path.is_file():
        old = pd.read_csv(path)
        keys = set(zip(new["model"], new["detector"], new["strategi"]))
        old = old[[k not in keys for k in zip(old["model"], old["detector"], old["strategi"])]]
        new = pd.concat([old.reindex(columns=SUMMARY_COLUMNS), new], ignore_index=True)
    new = new.sort_values(["model", "detector", "strategi"]).reset_index(drop=True)
    new.to_csv(path, index=False)
    return new


def _fingerprint(photos: list[Photo]) -> str:
    text = "\n".join(sorted(f"{p.role}|{p.label}|{p.sha}" for p in photos))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def run(model, detector, strategies, eval_dir, faces_dir, reports, db_path) -> pd.DataFrame:
    members = read_members(db_path)
    if not members:
        raise EvaluationError(["Belum ada anggota terdaftar di database."])
    photos, warnings = collect(eval_dir, faces_dir, members)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "cache").mkdir(exist_ok=True)

    entries, computed = extract_all(photos, model, detector, reports / "cache" / f"{model}_{detector}.npz")
    fingerprint = _fingerprint(photos)
    for other in sorted(reports.glob("*_info.json")):
        try:
            if json.loads(other.read_text(encoding="utf-8")).get("data_fingerprint") != fingerprint:
                warnings.append(f"{other.name} dihitung dari data yang berbeda; samakan datanya sebelum membandingkan di summary.csv.")
        except (OSError, json.JSONDecodeError):
            pass

    counts = Counter((p.role, p.label) for p in photos)
    base_info = {
        "model": model, "detector": detector,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "machine": {"cpu": platform.processor(), "system": platform.platform(), "python": platform.python_version()},
        "deepface": _deepface_version(), "probe_width": PROBE_WIDTH,
        "data_fingerprint": fingerprint,
        "photos": {f"{role}/{label}": n for (role, label), n in sorted(counts.items())},
        "no_face_gallery": sum(1 for p in photos if p.role == "gallery" and entries[p.cache_key].embedding is None),
        "multiple_faces": dict(Counter(p.role for p in photos if entries[p.cache_key].n_faces > 1)),
        "embeddings_computed_now": computed,
        "warnings": warnings,
    }
    rows = [evaluate_strategy(photos, entries, s, members, model, detector, reports, base_info) for s in strategies]
    summary = update_summary(reports, rows)

    for message in warnings:
        print(f"PERINGATAN: {message}")
    for row in rows:
        print(
            f"{row['model']} + {row['detector']} ({row['strategi']}): n_known {row['n_known']}, n_unknown {row['n_unknown']}, "
            f"EER {_fmt(row['eer'])} @ {_fmt(row['threshold_eer'])}, FAR min {_fmt(row['far_min'])} @ {row['threshold_far_min']:.2f} "
            f"(FRR {_fmt(row['frr_at_far_min'])}), latensi {_fmt(row['latency_mean'])} ± {_fmt(row['latency_sd'])} s"
        )
    print(f"Hasil ditulis ke {project_relative(reports)}/ (summary.csv, *.csv, *.png, *_confusion.csv, *_info.json).")
    return summary


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Evaluasi FAR, FRR, EER, dan latensi (PRD F5).")
    parser.add_argument("--model", default=settings.model_name)
    parser.add_argument("--detector", default=settings.detector_backend)
    parser.add_argument("--strategy", nargs="+", choices=STRATEGIES, default=list(STRATEGIES))
    parser.add_argument("--eval", type=Path, default=ROOT / "data" / "eval", help="folder known/ dan unknown/")
    parser.add_argument("--faces", type=Path, default=settings.faces_dir, help="folder galeri")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    args = parser.parse_args(argv)
    try:
        run(args.model, args.detector, list(dict.fromkeys(args.strategy)), args.eval, args.faces, args.reports, args.db)
    except EvaluationError as error:
        print("Evaluasi tidak dijalankan:", file=sys.stderr)
        for problem in error.problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
