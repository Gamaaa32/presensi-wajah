"""Recompute every gallery embedding with the model + detector currently set in .env.

Usage (Windows: .venv/Scripts/python, macOS: .venv/bin/python):
    python scripts/reembed_gallery.py --dry-run     # compute and report only, change nothing
    python scripts/reembed_gallery.py               # back up the DB, then update all embeddings
    python scripts/reembed_gallery.py --from-model Facenet512   # after changing MODEL_NAME: add embeddings
                                                                # for the new model from the same photos

Why: face_embeddings stores the model name but not the detector. The detector decides how the face
is cropped, so after changing DETECTOR_BACKEND the stored gallery no longer matches the kiosk frames.
Nothing errors; recognition just silently gets worse. Run this script after every detector change.

Model change: embeddings are only ever compared within one model, so after MODEL_NAME changes the gallery is
empty for the new model. --from-model takes the photos of the old model's rows and adds new rows for MODEL_NAME;
the old rows stay, so switching back needs no recomputation.

Same extraction as scripts/evaluate.py builds its gallery: original photo size, largest face.
All or nothing: if any photo is missing or has no face, the database is not touched.
"""

import argparse
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.db import connect, embedding_to_blob  # noqa: E402
from app.face.engine import largest_face  # noqa: E402


@dataclass
class ReembedResult:
    new_embeddings: dict[int, bytes] = field(default_factory=dict)  # face_embeddings.id -> blob
    per_person: Counter = field(default_factory=Counter)  # nim -> photos re-embedded
    problems: list[tuple[str, str]] = field(default_factory=list)  # (image_path, reason)
    multiple_faces: int = 0  # photos where the largest of several faces was used


def resolve_image(image_path: str, project_root: Path) -> Path:
    path = Path(image_path)
    return path if path.is_absolute() else project_root / path


def compute(conn: sqlite3.Connection, engine, model_name: str, project_root: Path) -> ReembedResult:
    """Embed the photos of `model_name`'s rows with `engine`, in memory; never writes to the database."""
    rows = conn.execute(
        """SELECT f.id, f.image_path, p.nim FROM face_embeddings f JOIN persons p ON p.id = f.person_id
           WHERE f.model_name = ? ORDER BY f.person_id, f.id""",
        (model_name,),
    ).fetchall()
    result = ReembedResult()
    for i, row in enumerate(rows, start=1):
        path = resolve_image(row["image_path"], project_root)
        if not path.is_file():
            result.problems.append((row["image_path"], "file tidak ditemukan"))
            continue
        faces = engine.embed(path, raise_errors=True)  # unreadable file / model error -> stops the script
        face = largest_face(faces)
        if face is None:
            result.problems.append((row["image_path"], "tidak ada wajah terdeteksi"))
            continue
        if len(faces) > 1:
            result.multiple_faces += 1
        result.new_embeddings[row["id"]] = embedding_to_blob(face["embedding"])
        result.per_person[row["nim"]] += 1
        if i % 10 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}")
    return result


def backup_db(db_path: Path) -> Path:
    """Consistent copy next to the DB (sqlite backup API, safe even if another connection is open)."""
    dest = db_path.with_name(f"{db_path.stem}-backup-{datetime.now():%Y%m%d-%H%M%S}.db")
    src = sqlite3.connect(db_path)
    try:
        dst = sqlite3.connect(dest)
        try:
            src.backup(dst)
        finally:
            dst.close()
    finally:
        src.close()
    return dest


def apply(conn: sqlite3.Connection, new_embeddings: dict[int, bytes]) -> int:
    """Write all new embeddings in one transaction; ids, paths and dates stay the same."""
    with conn:
        for row_id, blob in new_embeddings.items():
            conn.execute("UPDATE face_embeddings SET embedding = ? WHERE id = ?", (blob, row_id))
    return len(new_embeddings)


def add(conn: sqlite3.Connection, model_name: str, new_embeddings: dict[int, bytes]) -> int:
    """Insert one `model_name` row per source row (same person and photo), all in one transaction."""
    with conn:
        for source_id, blob in new_embeddings.items():
            conn.execute(
                """INSERT INTO face_embeddings (person_id, model_name, embedding, image_path)
                   SELECT person_id, ?, ?, image_path FROM face_embeddings WHERE id = ?""",
                (model_name, blob, source_id),
            )
    return len(new_embeddings)


def _count(conn: sqlite3.Connection, model_name: str) -> int:
    return conn.execute("SELECT COUNT(*) FROM face_embeddings WHERE model_name = ?", (model_name,)).fetchone()[0]


def run(conn, engine, model_name: str, db_path: Path, project_root: Path, dry_run: bool,
        from_model: str | None = None) -> int:
    """Without from_model: update model_name's embeddings in place. With it: add model_name rows from its photos."""
    if from_model is not None:
        if from_model == model_name:
            print(f"--from-model sama dengan MODEL_NAME ({model_name}); jalankan tanpa --from-model.")
            return 1
        existing = _count(conn, model_name)
        if existing:
            print(f"Model {model_name} sudah punya {existing} embedding galeri. Tidak ada yang diubah "
                  f"(jalankan tanpa --from-model untuk menghitung ulang).")
            return 1
    source = from_model or model_name
    result = compute(conn, engine, source, project_root)
    total = len(result.new_embeddings) + len(result.problems)
    print()
    if total == 0:
        print(f"Tidak ada embedding galeri untuk model {source}. Tidak ada yang diubah.")
        return 1
    for nim, count in sorted(result.per_person.items()):
        print(f"[{nim}] {count} foto")
    if result.multiple_faces:
        print(f"{result.multiple_faces} foto berisi >1 wajah; wajah terbesar yang dipakai.")
    if result.problems:
        print(f"GAGAL: {len(result.problems)} dari {total} foto bermasalah. Database TIDAK diubah.")
        for image_path, reason in result.problems:
            print(f"  - {image_path}: {reason}")
        return 1
    if dry_run:
        print(f"Dry-run: {total}/{total} foto berhasil dihitung. Database tidak diubah.")
        return 0
    backup = backup_db(db_path)
    print(f"Cadangan database: {backup.name}")
    if from_model is not None:
        added = add(conn, model_name, result.new_embeddings)
        print(f"Selesai: {added} embedding {model_name} ditambahkan dari foto galeri {from_model}.")
        return 0
    updated = apply(conn, result.new_embeddings)
    print(f"Selesai: {updated} embedding diperbarui.")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Hitung ulang embedding galeri dengan model + detector di .env.")
    parser.add_argument("--dry-run", action="store_true", help="hanya hitung dan laporkan, jangan ubah database")
    parser.add_argument("--from-model", metavar="NAMA",
                        help="buat embedding MODEL_NAME dari foto galeri model ini (setelah ganti model)")
    args = parser.parse_args(argv)

    settings = get_settings()
    if not settings.db_path.is_file():
        print(f"Database tidak ditemukan: {settings.db_path}", file=sys.stderr)
        return 1
    print(f"Model: {settings.model_name} | detector: {settings.detector_backend}")
    print("Hentikan server lebih dulu; galeri di memori server baru ikut berubah setelah server dijalankan ulang.")
    print("Memuat model (pertama kali bisa lama)...")
    from app.face.engine import FaceEngine  # imported here: loading TensorFlow takes seconds

    engine = FaceEngine(settings.model_name, settings.detector_backend)
    conn = connect(settings.db_path)
    try:
        return run(conn, engine, settings.model_name, settings.db_path, ROOT, args.dry_run, args.from_model)
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
