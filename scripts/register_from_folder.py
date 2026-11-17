"""Import the initial gallery from a folder (used before the web registration page exists).

Expected layout:
    <folder>/members.csv        columns: nim,name
    <folder>/<nim>/*.jpg|jpeg|png

Usage: .venv/Scripts/python scripts/register_from_folder.py data/import

For every member: create/find the person, keep only photos with exactly one detected face,
copy them to data/faces/<person_id>/ and store their embeddings (with the model name).
Old embeddings of the same model are replaced, but only if at least one new photo is valid.
"""

import argparse
import csv
import shutil
import sqlite3
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.db import connect, embedding_to_blob, init_db  # noqa: E402

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class MemberReport:
    nim: str
    name: str
    saved: int = 0
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (file name, reason)
    note: str = ""


@dataclass
class ImportResult:
    reports: list[MemberReport]
    unlisted_folders: list[str]  # sub-folders that are not in members.csv (ignored)


def read_members(csv_path: Path) -> list[tuple[str, str]]:
    """Read (nim, name) rows. NIM stays a string so leading zeros survive."""
    with open(csv_path, encoding="utf-8-sig", newline="") as f:  # utf-8-sig drops an Excel BOM
        reader = csv.DictReader(f)
        columns = {(c or "").strip().lower(): c for c in (reader.fieldnames or [])}
        if "nim" not in columns or "name" not in columns:
            raise ValueError(f"{csv_path.name} harus punya kolom 'nim' dan 'name' (ditemukan: {reader.fieldnames})")
        members = []
        for row in reader:
            nim = (row[columns["nim"]] or "").strip()
            name = (row[columns["name"]] or "").strip()
            if nim and name:
                members.append((nim, name))
    return members


def _get_or_create_person(conn: sqlite3.Connection, nim: str, name: str) -> int:
    row = conn.execute("SELECT id, name FROM persons WHERE nim = ?", (nim,)).fetchone()
    if row is None:
        cur = conn.execute("INSERT INTO persons (name, nim) VALUES (?, ?)", (name, nim))
        conn.commit()
        return cur.lastrowid
    if row["name"] != name:  # the CSV is the source of truth for the name
        conn.execute("UPDATE persons SET name = ? WHERE id = ?", (name, row["id"]))
        conn.commit()
    return row["id"]


def _relative_posix(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()


def import_member(conn, engine, model_name, nim, name, photo_dir: Path, faces_dir: Path, project_root: Path) -> MemberReport:
    person_id = _get_or_create_person(conn, nim, name)
    report = MemberReport(nim=nim, name=name)

    if not photo_dir.is_dir():
        report.note = f"folder foto tidak ditemukan: {photo_dir.name}"
        return report
    photos = sorted(p for p in photo_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not photos:
        report.note = "tidak ada file .jpg/.jpeg/.png"
        return report

    valid = []  # (photo path, embedding)
    for photo in photos:
        faces = engine.embed(photo)
        if len(faces) == 0:
            report.skipped.append((photo.name, "tidak ada wajah terdeteksi"))
        elif len(faces) > 1:
            report.skipped.append((photo.name, f"{len(faces)} wajah terdeteksi (harus tepat 1)"))
        else:
            valid.append((photo, faces[0]["embedding"]))

    if not valid:
        report.note = "tidak ada foto valid; embedding lama (jika ada) dipertahankan"
        return report

    dest_dir = faces_dir / str(person_id)
    dest_dir.mkdir(parents=True, exist_ok=True)
    with conn:  # one transaction: either the old embeddings are replaced completely or not at all
        conn.execute("DELETE FROM face_embeddings WHERE person_id = ? AND model_name = ?", (person_id, model_name))
        for photo, embedding in valid:
            dest = dest_dir / photo.name
            shutil.copy2(photo, dest)
            conn.execute(
                "INSERT INTO face_embeddings (person_id, model_name, embedding, image_path) VALUES (?, ?, ?, ?)",
                (person_id, model_name, embedding_to_blob(embedding), _relative_posix(dest, project_root)),
            )
    report.saved = len(valid)
    return report


def import_folder(folder: Path, engine, conn, model_name: str, faces_dir: Path, project_root: Path) -> ImportResult:
    members_csv = folder / "members.csv"
    if not members_csv.is_file():
        raise FileNotFoundError(f"members.csv tidak ditemukan di {folder}")
    members = read_members(members_csv)

    reports = [
        import_member(conn, engine, model_name, nim, name, folder / nim, faces_dir, project_root)
        for nim, name in members
    ]
    listed = {nim for nim, _ in members}
    unlisted = sorted(p.name for p in folder.iterdir() if p.is_dir() and p.name not in listed)
    return ImportResult(reports=reports, unlisted_folders=unlisted)


def print_summary(result: ImportResult) -> None:
    print()
    print("Ringkasan impor")
    print("---------------")
    for r in result.reports:
        print(f"[{r.nim}] {r.name}: tersimpan {r.saved}, dilewati {len(r.skipped)}")
        for file_name, reason in r.skipped:
            print(f"    - {file_name}: {reason}")
        if r.note:
            print(f"    ! {r.note}")
    for folder_name in result.unlisted_folders:
        print(f"Folder '{folder_name}' tidak ada di members.csv, diabaikan.")
    print(f"Total foto tersimpan: {sum(r.saved for r in result.reports)}")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Impor galeri wajah awal dari sebuah folder.")
    parser.add_argument("folder", type=Path, help="folder berisi members.csv dan sub-folder <nim>/")
    args = parser.parse_args(argv)

    folder = args.folder if args.folder.is_absolute() else ROOT / args.folder
    if not folder.is_dir():
        print(f"Folder tidak ditemukan: {folder}", file=sys.stderr)
        return 1
    if not (folder / "members.csv").is_file():
        print(f"members.csv tidak ditemukan di {folder}", file=sys.stderr)
        return 1

    settings = get_settings()
    init_db(settings.db_path)
    print(f"Model: {settings.model_name} | detector: {settings.detector_backend}")
    print("Memuat model (pertama kali bisa lama)...")
    from app.face.engine import FaceEngine  # imported here: loading TensorFlow takes seconds

    engine = FaceEngine(settings.model_name, settings.detector_backend)
    conn = connect(settings.db_path)
    try:
        result = import_folder(folder, engine, conn, settings.model_name, ROOT / "data" / "faces", ROOT)
    finally:
        conn.close()
    print_summary(result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
