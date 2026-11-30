import cv2
import numpy as np
import pytest

from app.face.engine import FaceEngine, largest_face, significant_faces


def _face(w, h, confidence=0.9):
    return {"embedding": np.zeros(512, dtype=np.float32), "area": {"x": 0, "y": 0, "w": w, "h": h}, "confidence": confidence}


def _jpeg_bytes(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


class FakeDeepFace:
    """Stands in for the deepface module so these tests never load a model."""

    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.built = []
        self.calls = []

    def build_model(self, model_name, task="facial_recognition"):
        self.built.append((model_name, task))

    def represent(self, img, **kwargs):
        self.calls.append((img, kwargs))
        if kwargs.get("detector_backend") == "skip":
            return []  # warm-up call
        if self.error is not None:
            raise self.error
        return self.result


def _engine(fake):
    engine = FaceEngine("Facenet512", "opencv", deepface_module=fake)
    fake.calls.clear()  # forget the warm-up calls
    return engine


def _raw_face(x=10, y=20, w=100, h=120, confidence=0.99, dim=512):
    return {
        "embedding": list(np.linspace(0, 1, dim)),
        "facial_area": {"x": x, "y": y, "w": w, "h": h, "left_eye": (1, 2), "right_eye": (3, 4)},
        "face_confidence": confidence,
    }


# ---- largest_face -----------------------------------------------------------------------------

def test_largest_face_empty_list_returns_none():
    assert largest_face([]) is None


def test_largest_face_picks_biggest_area():
    small, big, wide = _face(50, 50), _face(120, 100), _face(200, 30)
    assert largest_face([small, big, wide]) is big


# ---- embed() with a fake DeepFace -------------------------------------------------------------

def test_models_are_built_once_at_construction():
    fake = FakeDeepFace(result=[])
    engine = FaceEngine("Facenet512", "opencv", deepface_module=fake)
    engine.embed(np.zeros((50, 50, 3), dtype=np.uint8))
    engine.embed(np.zeros((50, 50, 3), dtype=np.uint8))
    assert fake.built == [("Facenet512", "facial_recognition"), ("opencv", "face_detector")]


def test_embed_converts_results():
    fake = FakeDeepFace(result=[_raw_face()])
    faces = _engine(fake).embed(_jpeg_bytes(np.full((64, 64, 3), 200, dtype=np.uint8)))
    assert len(faces) == 1
    face = faces[0]
    assert face["embedding"].dtype == np.float32
    assert face["embedding"].shape == (512,)
    assert face["area"] == {"x": 10, "y": 20, "w": 100, "h": 120}
    assert face["confidence"] == pytest.approx(0.99)


def test_embed_passes_decoded_bgr_array_and_config_to_deepface():
    fake = FakeDeepFace(result=[])
    _engine(fake).embed(_jpeg_bytes(np.full((64, 48, 3), 200, dtype=np.uint8)))
    img, kwargs = fake.calls[0]
    assert isinstance(img, np.ndarray) and img.shape == (64, 48, 3)
    assert kwargs["model_name"] == "Facenet512"
    assert kwargs["detector_backend"] == "opencv"
    assert kwargs["enforce_detection"] is True


def test_embed_accepts_path(tmp_path):
    path = tmp_path / "foto uji.jpg"  # space in the name on purpose
    path.write_bytes(_jpeg_bytes(np.full((40, 40, 3), 100, dtype=np.uint8)))
    fake = FakeDeepFace(result=[_raw_face()])
    assert len(_engine(fake).embed(path)) == 1
    assert len(_engine(fake).embed(str(path))) == 1


def test_embed_no_face_returns_empty_list():
    fake = FakeDeepFace(error=ValueError("Face could not be detected in numpy array."))
    assert _engine(fake).embed(np.zeros((50, 50, 3), dtype=np.uint8)) == []


def test_embed_unexpected_error_does_not_leak():
    fake = FakeDeepFace(error=RuntimeError("boom"))
    assert _engine(fake).embed(np.zeros((50, 50, 3), dtype=np.uint8)) == []


@pytest.mark.parametrize("bad_input", [b"", b"this is not an image", "does/not/exist.jpg", np.zeros((5, 5))])
def test_unreadable_input_returns_empty_without_calling_deepface(bad_input):
    fake = FakeDeepFace(result=[_raw_face()])
    assert _engine(fake).embed(bad_input) == []
    assert fake.calls == []


def test_non_finite_embedding_is_dropped():
    bad = _raw_face()
    bad["embedding"][0] = float("nan")
    fake = FakeDeepFace(result=[bad, _raw_face()])
    assert len(_engine(fake).embed(np.zeros((50, 50, 3), dtype=np.uint8))) == 1


def test_multiple_faces_are_all_returned():
    fake = FakeDeepFace(result=[_raw_face(w=50, h=50), _raw_face(w=90, h=90)])
    faces = _engine(fake).embed(np.zeros((50, 50, 3), dtype=np.uint8))
    assert len(faces) == 2
    assert largest_face(faces)["area"]["w"] == 90


def test_significant_faces_keeps_comparable_faces_largest_first():
    def f(w):
        return {"embedding": np.zeros(4, dtype=np.float32), "area": {"x": 0, "y": 0, "w": w, "h": w}, "confidence": 0.9}

    assert significant_faces([], 0.25) == []
    kept = significant_faces([f(40), f(100), f(50), f(49)], 0.25)  # 50x50 = exactly 25% of 100x100
    assert [x["area"]["w"] for x in kept] == [100, 50]


# ---- real model (slow) ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real_engine():
    return FaceEngine("Facenet512", "opencv")


@pytest.mark.slow
def test_real_model_plain_synthetic_image_has_no_face(real_engine):
    plain = np.full((480, 640, 3), 128, dtype=np.uint8)
    assert real_engine.embed(plain) == []
    assert real_engine.embed(_jpeg_bytes(plain)) == []


@pytest.mark.slow
def test_real_model_random_noise_has_no_face(real_engine):
    noise = np.random.default_rng(0).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    assert real_engine.embed(noise) == []


@pytest.mark.slow
def test_real_deepface_output_contract(real_engine):
    """Guards against DeepFace upgrades changing the result format we depend on."""
    blank = np.full((160, 160, 3), 127, dtype=np.uint8)
    result = real_engine._deepface.represent(
        blank, model_name="Facenet512", detector_backend="skip", enforce_detection=False
    )
    assert len(result) == 1
    assert len(result[0]["embedding"]) == 512
    assert {"x", "y", "w", "h"} <= set(result[0]["facial_area"])
    assert "face_confidence" in result[0]


# ---- raise_errors (used by the evaluation script) ---------------------------------------------

def test_raise_errors_still_returns_empty_for_no_face():
    fake = FakeDeepFace(error=ValueError("Face could not be detected in numpy array.Please confirm..."))
    assert _engine(fake).embed(np.zeros((50, 50, 3), dtype=np.uint8), raise_errors=True) == []


@pytest.mark.parametrize("error", [RuntimeError("model broke"), ValueError("Input img must be 3 dimensional")])
def test_raise_errors_lets_model_failures_through(error):
    engine = _engine(FakeDeepFace(error=error))
    with pytest.raises(type(error)):
        engine.embed(np.zeros((50, 50, 3), dtype=np.uint8), raise_errors=True)
    assert engine.embed(np.zeros((50, 50, 3), dtype=np.uint8)) == []  # the server keeps swallowing it


def test_raise_errors_on_unreadable_image():
    engine = _engine(FakeDeepFace(result=[]))
    with pytest.raises(ValueError):
        engine.embed(b"not an image", raise_errors=True)
