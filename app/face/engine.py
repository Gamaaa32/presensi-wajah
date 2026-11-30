"""Face engine: thin wrapper around DeepFace (detect -> align -> embedding).

The model is loaded once, in the constructor. `embed()` never raises: any problem
(unreadable image, no face, model error) is logged and results in an empty list.
"""

import logging
import os
import threading
from pathlib import Path
from typing import Any, TypedDict

import cv2
import numpy as np

logger = logging.getLogger(__name__)

ImageInput = str | os.PathLike | bytes | bytearray | np.ndarray
NO_FACE_MESSAGE = "Face could not be detected"  # start of DeepFace's ValueError text when there is no face


class FaceResult(TypedDict):
    embedding: np.ndarray  # float32 vector, 512-d for Facenet512 and ArcFace
    area: dict  # {"x", "y", "w", "h"} in pixels, top-left corner + size
    confidence: float  # detector confidence (scale depends on the detector backend)


def largest_face(faces: list[FaceResult]) -> FaceResult | None:
    """Return the face with the biggest bounding box, or None if the list is empty."""
    if not faces:
        return None
    return max(faces, key=lambda f: f["area"]["w"] * f["area"]["h"])


def significant_faces(faces: list[FaceResult], min_area_ratio: float) -> list[FaceResult]:
    """Faces whose box area is at least `min_area_ratio` x the largest one, largest first.

    Used by registration to ignore small background detections (people walking by further
    away, small false detections) while still catching a second person standing close.
    """
    if not faces:
        return []
    by_size = sorted(faces, key=lambda f: f["area"]["w"] * f["area"]["h"], reverse=True)
    largest_area = by_size[0]["area"]["w"] * by_size[0]["area"]["h"]
    return [f for f in by_size if f["area"]["w"] * f["area"]["h"] >= min_area_ratio * largest_area]


def _load_image(image: ImageInput) -> np.ndarray | None:
    """Turn a path, JPEG/PNG bytes or a BGR ndarray into a BGR ndarray; None if unreadable."""
    try:
        if isinstance(image, np.ndarray):
            return image if image.ndim == 3 else None
        if isinstance(image, (bytes, bytearray)):
            buffer = np.frombuffer(image, dtype=np.uint8)
        else:
            # np.fromfile + imdecode instead of cv2.imread: imread fails on non-ASCII Windows paths.
            buffer = np.fromfile(Path(image), dtype=np.uint8)
        if buffer.size == 0:
            return None
        return cv2.imdecode(buffer, cv2.IMREAD_COLOR)  # None if the data is not an image
    except (OSError, TypeError, ValueError):
        logger.warning("Could not read image input of type %s", type(image).__name__)
        return None


class FaceEngine:
    def __init__(self, model_name: str, detector_backend: str, deepface_module: Any = None):
        """Load the recognition model and the face detector once.

        `deepface_module` exists only so tests can inject a fake; leave it as None in real use.
        Importing deepface takes several seconds (TensorFlow), so it is imported here, not at module top.
        """
        if deepface_module is None:
            from deepface import DeepFace as deepface_module

        self.model_name = model_name
        self.detector_backend = detector_backend
        self._deepface = deepface_module
        # TensorFlow inference is not guaranteed thread-safe; the kiosk is a single client anyway.
        self._lock = threading.Lock()

        # DeepFace caches built models internally, so represent() reuses these instead of reloading.
        self._deepface.build_model(model_name, task="facial_recognition")
        self._deepface.build_model(detector_backend, task="face_detector")
        self._warm_up()

    def _warm_up(self) -> None:
        """Run both networks once so the first real request is not slow (TensorFlow builds lazily)."""
        blank = np.full((160, 160, 3), 127, dtype=np.uint8)
        try:
            # detector "skip" treats the whole image as the face -> exercises the embedding network
            self._deepface.represent(
                blank, model_name=self.model_name, detector_backend="skip", enforce_detection=False
            )
        except Exception:
            logger.exception("Warm-up of the recognition model failed")
        self.embed(blank)  # exercises the detector (finds no face, returns [])

    def embed(self, image: ImageInput, raise_errors: bool = False) -> list[FaceResult]:
        """Detect faces and return one result per face; [] if none or on any error.

        raise_errors=True (used by the evaluation) still returns [] when there is simply no face, but
        raises on an unreadable image or a model failure, so such a failure can never be counted as
        "no face detected" and silently change FAR/FRR.
        """
        img = _load_image(image)
        if img is None:
            if raise_errors:
                raise ValueError(f"unreadable image: {type(image).__name__}")
            return []

        try:
            with self._lock:
                raw = self._deepface.represent(
                    img,
                    model_name=self.model_name,
                    detector_backend=self.detector_backend,
                    enforce_detection=True,  # raises ValueError when there is no face
                    align=True,
                )
        except ValueError as exc:
            if raise_errors and NO_FACE_MESSAGE not in str(exc):
                raise
            return []  # DeepFace's way of saying "no face detected"
        except Exception:
            if raise_errors:
                raise
            logger.exception("DeepFace.represent failed")
            return []

        faces: list[FaceResult] = []
        for item in raw:
            embedding = np.asarray(item["embedding"], dtype=np.float32)
            if embedding.ndim != 1 or not np.all(np.isfinite(embedding)):
                continue
            area = item["facial_area"]
            faces.append(
                {
                    "embedding": embedding,
                    "area": {k: int(area[k]) for k in ("x", "y", "w", "h")},
                    "confidence": float(item.get("face_confidence", 0.0)),
                }
            )
        return faces
