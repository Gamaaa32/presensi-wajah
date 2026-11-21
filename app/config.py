"""Application settings, read from environment variables / the .env file."""

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Default cosine-distance thresholds shipped with DeepFace (PRD section 8).
DEFAULT_THRESHOLDS = {
    "Facenet512": 0.30,
    "ArcFace": 0.68,
}

VALID_STRATEGIES = ("min", "top3")


@dataclass(frozen=True)
class Settings:
    model_name: str
    detector_backend: str
    threshold: float
    gallery_strategy: str
    confirm_frames: int
    admin_username: str
    admin_password_hash: str
    secret_key: str
    db_path: Path
    faces_dir: Path  # gallery photos: <faces_dir>/<person_id>/*.jpg
    threshold_is_default: bool = False  # True when THRESHOLD was left empty (model default in use)


def _resolve_threshold(raw: str, model_name: str) -> float:
    """Use THRESHOLD if set, otherwise the model's default."""
    if raw.strip():
        return float(raw)
    if model_name not in DEFAULT_THRESHOLDS:
        raise ValueError(
            f"THRESHOLD is empty and model '{model_name}' has no default threshold. "
            f"Set THRESHOLD in .env (known defaults: {', '.join(DEFAULT_THRESHOLDS)})."
        )
    return DEFAULT_THRESHOLDS[model_name]


@lru_cache
def get_settings() -> Settings:
    """Read settings once. Tests can call get_settings.cache_clear() after changing env vars."""
    # Real environment variables win over the .env file (override=False).
    load_dotenv(PROJECT_ROOT / ".env", override=False, encoding="utf-8")

    model_name = os.getenv("MODEL_NAME", "Facenet512")
    strategy = os.getenv("GALLERY_STRATEGY", "min")
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"GALLERY_STRATEGY must be one of {VALID_STRATEGIES}, got '{strategy}'.")

    db_path = Path(os.getenv("DB_PATH", "app.db"))
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path
    faces_dir = Path(os.getenv("FACES_DIR", "data/faces"))
    if not faces_dir.is_absolute():
        faces_dir = PROJECT_ROOT / faces_dir

    return Settings(
        model_name=model_name,
        detector_backend=os.getenv("DETECTOR_BACKEND", "opencv"),
        threshold=_resolve_threshold(os.getenv("THRESHOLD", ""), model_name),
        gallery_strategy=strategy,
        confirm_frames=int(os.getenv("CONFIRM_FRAMES", "3")),
        admin_username=os.getenv("ADMIN_USERNAME", "admin"),
        admin_password_hash=os.getenv("ADMIN_PASSWORD_HASH", ""),
        secret_key=os.getenv("SECRET_KEY", "ganti-dengan-string-acak-panjang"),
        db_path=db_path,
        faces_dir=faces_dir,
        threshold_is_default=not os.getenv("THRESHOLD", "").strip(),
    )


def project_relative(path: Path, root: Path = PROJECT_ROOT) -> str:
    """`path` relative to `root` with forward slashes (stored in the DB); absolute if it lies outside."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()
