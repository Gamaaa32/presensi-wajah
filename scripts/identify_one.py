"""Identify the largest face in one photo against the gallery in the database.

Usage (Windows: .venv/Scripts/python, macOS: .venv/bin/python): python scripts/identify_one.py <path-to-photo>

Prints the nearest person, the distance, the threshold and the decision. The photo is never displayed.
"""

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import get_settings  # noqa: E402
from app.db import connect, load_gallery, load_people  # noqa: E402
from app.face.engine import largest_face  # noqa: E402
from app.face.matcher import decide  # noqa: E402


@dataclass
class IdentifyResult:
    status: str  # "match" | "unknown" | "no_face" | "empty_gallery"
    faces_found: int = 0
    threshold: float = 0.0
    nearest_person_id: int | None = None  # closest person, even when the decision is unknown
    nearest_distance: float | None = None
    ranking: list[tuple[int, float]] = field(default_factory=list)  # (person_id, distance), closest first


def identify(image_path, engine, gallery, strategy: str, threshold: float) -> IdentifyResult:
    if gallery.is_empty:
        return IdentifyResult(status="empty_gallery", threshold=threshold)

    faces = engine.embed(image_path)
    if not faces:
        return IdentifyResult(status="no_face", threshold=threshold)

    face = largest_face(faces)
    distances = gallery.distances(face["embedding"], strategy)
    person_id, nearest = decide(distances, threshold)
    ranking = sorted(distances.items(), key=lambda item: (item[1], item[0]))
    return IdentifyResult(
        status="match" if person_id is not None else "unknown",
        faces_found=len(faces),
        threshold=threshold,
        nearest_person_id=ranking[0][0],
        nearest_distance=nearest,
        ranking=ranking,
    )


def print_result(result: IdentifyResult, people: dict[int, tuple[str, str]], settings, image_path: Path) -> None:
    def label(person_id: int) -> str:
        nim, name = people.get(person_id, ("?", "?"))
        return f"{name} ({nim})"

    print(f"Berkas     : {image_path}")
    print(f"Model      : {settings.model_name} | detector: {settings.detector_backend} | strategi: {settings.gallery_strategy}")

    if result.status == "empty_gallery":
        print("Galeri kosong untuk model ini. Jalankan dulu scripts/register_from_folder.py data/import, atau daftarkan anggota lewat /admin/register.")
        return
    if result.status == "no_face":
        print("Wajah      : tidak terdeteksi")
        return

    extra = " (yang terbesar dipakai)" if result.faces_found > 1 else ""
    print(f"Wajah      : {result.faces_found} terdeteksi{extra}")
    print(f"Kandidat   : {label(result.nearest_person_id)}")
    print(f"Jarak      : {result.nearest_distance:.4f}")
    print(f"Threshold  : {result.threshold:.4f}")
    if result.status == "match":
        print(f"Keputusan  : COCOK -> {label(result.nearest_person_id)} (jarak < threshold)")
    else:
        print("Keputusan  : UNKNOWN (jarak >= threshold, kandidat di atas hanya yang terdekat)")
    print("Peringkat  :")
    for person_id, distance in result.ranking:
        print(f"    {distance:.4f}  {label(person_id)}")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Kenali wajah terbesar pada satu foto.")
    parser.add_argument("image", type=Path, help="path ke foto")
    args = parser.parse_args(argv)

    image_path = args.image if args.image.is_absolute() else Path.cwd() / args.image
    if not image_path.is_file():
        print(f"Foto tidak ditemukan: {image_path}", file=sys.stderr)
        return 1

    settings = get_settings()
    if not settings.db_path.is_file():
        print(f"Database belum ada ({settings.db_path.name}). Jalankan dulu register_from_folder.py.", file=sys.stderr)
        return 1

    conn = connect(settings.db_path)
    try:
        gallery = load_gallery(conn, settings.model_name)
        people = load_people(conn)
    finally:
        conn.close()

    if gallery.is_empty:  # no point loading the model just to say this
        print_result(IdentifyResult(status="empty_gallery", threshold=settings.threshold), people, settings, image_path)
        return 1

    from app.face.engine import FaceEngine  # imported here: loading TensorFlow takes seconds

    print("Memuat model...")
    engine = FaceEngine(settings.model_name, settings.detector_backend)
    result = identify(image_path, engine, gallery, settings.gallery_strategy, settings.threshold)
    print()
    print_result(result, people, settings, image_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
