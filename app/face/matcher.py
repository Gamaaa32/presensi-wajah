"""Matching logic: cosine distance, gallery, threshold decision, multi-frame confirmation.

Pure numpy/Python on purpose: no DeepFace, no database, no FastAPI. This keeps it fast to test
with hand-made vectors (PRD section 5, rules 3-5).

How the recognize endpoint is expected to drive the stateful helpers, once per frame:

    unknown      -> counter.update(None)          + unknown_tracker.update_unknown(nearest_distance)
    no face      -> counter.update(None)          + unknown_tracker.reset()
    member match -> counter.update(person_id)     + unknown_tracker.reset()
    session opened/closed -> counter.reset() and unknown_tracker.reset()

Both helpers are global to the server (one kiosk), see PRD section 5 rule 4 (Keputusan v2.1).
"""

from collections.abc import Mapping, Sequence

import numpy as np

STRATEGIES = ("min", "top3")
TOP_K = 3


# ---- distances --------------------------------------------------------------------------------

def cosine_distances(x: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine distance (1 - cosine similarity) from vector `x` to every row of `matrix`.

    Computed in float64 (engine embeddings are float32) and clipped to [0, 2] so that identical
    vectors give 0.0 instead of a tiny negative rounding error.
    Raises ValueError for zero-length vectors or mismatching dimensions rather than returning a wrong number.
    """
    x = np.asarray(x, dtype=np.float64)
    matrix = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"x must be a 1-D vector, got shape {x.shape}")
    if matrix.ndim != 2 or matrix.shape[1] != x.shape[0]:
        raise ValueError(f"dimension mismatch: x has {x.shape[0]} values, matrix has shape {matrix.shape}")

    x_norm = np.linalg.norm(x)
    row_norms = np.linalg.norm(matrix, axis=1)
    if x_norm == 0 or np.any(row_norms == 0):
        raise ValueError("cannot compute cosine distance for a zero vector")

    similarity = (matrix @ x) / (row_norms * x_norm)
    return np.clip(1.0 - similarity, 0.0, 2.0)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine distance between two vectors: 0 = same direction, 1 = unrelated, 2 = opposite."""
    return float(cosine_distances(a, np.asarray(b, dtype=np.float64)[None, :])[0])


# ---- gallery ----------------------------------------------------------------------------------

class Gallery:
    """Reference embeddings per person_id.

    To refresh after a registration/deletion, build a new Gallery and swap the reference;
    no locking is needed here. Picking only the embeddings of the active model is the loader's job.
    """

    def __init__(self) -> None:
        self._by_person: dict[int, np.ndarray] = {}

    @property
    def person_ids(self) -> list[int]:
        return sorted(self._by_person)

    @property
    def dim(self) -> int | None:
        """Embedding dimension, or None while the gallery is empty."""
        for matrix in self._by_person.values():
            return int(matrix.shape[1])
        return None

    @property
    def is_empty(self) -> bool:
        return not self._by_person

    def __len__(self) -> int:
        """Number of people (not embeddings)."""
        return len(self._by_person)

    def add(self, person_id: int, embeddings: np.ndarray | Sequence[np.ndarray]) -> None:
        """Add one or more embeddings (shape (n, d), or a list of (d,) vectors) for a person."""
        new = np.asarray(embeddings, dtype=np.float32)
        if new.ndim == 1:
            new = new[None, :]
        if new.ndim != 2 or new.shape[0] == 0:
            raise ValueError(f"embeddings must be shape (n, d) with n >= 1, got {new.shape}")
        if self.dim is not None and new.shape[1] != self.dim:
            raise ValueError(f"embedding dimension {new.shape[1]} does not match gallery dimension {self.dim}")
        if person_id in self._by_person:
            new = np.vstack([self._by_person[person_id], new])
        self._by_person[person_id] = new

    def remove(self, person_id: int) -> None:
        self._by_person.pop(person_id, None)

    def distances(self, x: np.ndarray, strategy: str = "min") -> dict[int, float]:
        """Distance from `x` to each person.

        "min":  smallest distance to any of the person's embeddings.
        "top3": mean of the 3 smallest distances (mean of all of them if the person has fewer than 3).
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"strategy must be one of {STRATEGIES}, got '{strategy}'")
        x = np.asarray(x, dtype=np.float64)
        if self.dim is not None and (x.ndim != 1 or x.shape[0] != self.dim):
            raise ValueError(f"query has shape {x.shape}, gallery dimension is {self.dim}")

        result: dict[int, float] = {}
        for person_id, matrix in self._by_person.items():
            d = cosine_distances(x, matrix)
            if strategy == "min":
                result[person_id] = float(d.min())
            else:
                k = min(TOP_K, d.size)
                result[person_id] = float(np.sort(d)[:k].mean())
        return result


# ---- decision ---------------------------------------------------------------------------------

def decide(distances: Mapping[int, float], threshold: float) -> tuple[int | None, float | None]:
    """Return (person_id or None, nearest_distance or None).

    The candidate is the person with the smallest distance, accepted only if distance < threshold
    (a distance exactly equal to the threshold is unknown). The nearest distance is returned
    even when the result is unknown, because unknown events log it. Ties go to the lowest
    person_id so the result is deterministic. An empty gallery gives (None, None).
    """
    if not distances:
        return None, None
    person_id, nearest = min(distances.items(), key=lambda item: (item[1], item[0]))
    nearest = float(nearest)
    if nearest < threshold:
        return person_id, nearest
    return None, nearest


# ---- multi-frame confirmation -----------------------------------------------------------------

class ConfirmationCounter:
    """Counts consecutive frames that agree on the same candidate (PRD section 5 rule 4).

    Same candidate as the previous frame: +1. Different candidate: back to 1.
    None (unknown or no face): back to 0. The count stops at `required`, so the UI never shows 4/3.
    Whether attendance was newly recorded is decided by the endpoint (database), not here.
    """

    def __init__(self, required: int = 3) -> None:
        if required < 1:
            raise ValueError("required must be at least 1")
        self.required = required
        self.count = 0
        self.candidate: int | None = None

    @property
    def confirmed(self) -> bool:
        return self.count >= self.required

    def update(self, candidate: int | None) -> int:
        """Feed the candidate of the current frame; returns the new count."""
        if candidate is None:
            self.reset()
        elif candidate == self.candidate:
            self.count = min(self.count + 1, self.required)
        else:
            self.candidate = candidate
            self.count = 1
        return self.count

    def reset(self) -> None:
        self.count = 0
        self.candidate = None


class UnknownRunTracker:
    """Decides when to log an unknown event: one per run of `required` consecutive unknown frames.

    The event carries the smallest nearest-distance seen during that run. After it fires, further
    unknown frames of the same run return None; a new event needs reset() (no face, or a member
    recognised) followed by `required` more unknown frames (PRD section 5 rule 4, Keputusan v2.1).
    """

    def __init__(self, required: int = 3) -> None:
        if required < 1:
            raise ValueError("required must be at least 1")
        self.required = required
        self.reset()

    def reset(self) -> None:
        self._run_length = 0
        self._run_min: float | None = None
        self._fired = False

    def update_unknown(self, nearest_distance: float) -> float | None:
        """Feed one unknown frame. Returns the distance to log on the frame that completes a run, else None."""
        self._run_length = min(self._run_length + 1, self.required)
        if self._run_min is None or nearest_distance < self._run_min:
            self._run_min = float(nearest_distance)
        if self._run_length >= self.required and not self._fired:
            self._fired = True
            return self._run_min
        return None
