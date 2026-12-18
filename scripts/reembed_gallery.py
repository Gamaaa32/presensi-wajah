"""Recompute every gallery embedding with the model + detector currently set in .env.

Usage (Windows: .venv/Scripts/python, macOS: .venv/bin/python):
    python scripts/reembed_gallery.py --dry-run     # compute and report only, change nothing
    python scripts/reembed_gallery.py               # back up the DB, then update all embeddings

Why: face_embeddings stores the model name but not the detector. The detector decides how the face
is cropped, so after changing DETECTOR_BACKEND the stored gallery no longer matches the kiosk frames.
Nothing errors; recognition just silently gets worse. Run this script after every detector change.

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
    """Compute the new embeddings in memory; never writes to the database."""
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


def run(conn, engine, model_name: str, db_path: Path, project_root: Path, dry_run: bool) -> int:
    result = compute(conn, engine, model_name, project_root)
    total = len(result.new_embeddings) + len(result.problems)
    print()
    if total == 0:
        print(f"Tidak ada embedding galeri untuk model {model_name}. Tidak ada yang diubah.")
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
    updated = apply(conn, result.new_embeddings)
    print(f"Selesai: {updated} embedding diperbarui.")
    return 0


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Hitung ulang embedding galeri dengan model + detector di .env.")
    parser.add_argument("--dry-run", action="store_true", help="hanya hitung dan laporkan, jangan ubah database")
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
        return run(conn, engine, settings.model_name, settings.db_path, ROOT, args.dry_run)
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
