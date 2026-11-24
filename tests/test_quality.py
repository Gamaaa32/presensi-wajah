"""Frame quality checks for automatic registration photos (synthetic images, no real faces)."""

import numpy as np
import pytest

from app.face import quality
from app.face.quality import check_face_quality

W, H = 640, 360


def textured(mean=128, spread=60, seed=0):
    """Random coarse texture: sharp enough, with a controllable brightness."""
    rng = np.random.default_rng(seed)
    small = rng.integers(mean - spread, mean + spread + 1, size=(H // 4, W // 4), dtype=np.int32)
    big = np.kron(np.clip(small, 0, 255).astype(np.uint8), np.ones((4, 4), dtype=np.uint8))
    return np.repeat(big[:, :, None], 3, axis=2)


def centred(w=160, h=160, dx=0, dy=0):
    return {"x": int((W - w) / 2 + dx), "y": int((H - h) / 2 + dy), "w": w, "h": h}


def reason(image, area):
    result = check_face_quality(image, area)
    return None if result is None else result[0]


def test_good_frame_passes():
    assert check_face_quality(textured(), centred()) is None


@pytest.mark.parametrize(
    "image, area, expected",
    [
        (textured(), centred(w=60, h=60), "face_too_small"),
        (textured(), centred(w=340, h=340), "face_too_large"),
        (textured(), centred(dx=-150), "off_center"),
        (textured(), centred(dx=150), "off_center"),
        (textured(), centred(dy=-100), "off_center"),
        (textured(), centred(dy=100), "off_center"),
        (textured(mean=25, spread=25), centred(), "too_dark"),
        (textured(mean=235, spread=20), centred(), "too_bright"),
        (np.full((H, W, 3), 128, dtype=np.uint8), centred(), "blurry"),
    ],
    ids=["small", "large", "left", "right", "high", "low", "dark", "bright", "flat"],
)
def test_each_problem_is_reported_with_a_message(image, area, expected):
    result = check_face_quality(image, area)
    assert result is not None and result[0] == expected
    assert result[1]  # shown to the user as guidance


def test_size_limits_are_inclusive():
    smallest = int(np.ceil(quality.MIN_FACE_WIDTH * W))
    largest = int(quality.MAX_FACE_WIDTH * W)
    assert reason(textured(), centred(w=smallest, h=smallest)) is None
    assert reason(textured(), centred(w=smallest - 1, h=smallest)) == "face_too_small"
    assert reason(textured(), centred(w=largest, h=200)) is None
    assert reason(textured(), centred(w=largest + 1, h=200)) == "face_too_large"


def test_only_the_face_area_decides_brightness():
    image = textured(mean=235, spread=20)  # bright background
    face = textured(mean=120, spread=50, seed=1)
    a = centred()
    image[a["y"] : a["y"] + a["h"], a["x"] : a["x"] + a["w"]] = face[a["y"] : a["y"] + a["h"], a["x"] : a["x"] + a["w"]]
    assert reason(image, a) is None


def test_blurring_a_good_frame_makes_it_blurry():
    import cv2

    blurred = cv2.GaussianBlur(textured(), (0, 0), 12)
    assert reason(blurred, centred()) == "blurry"


def test_box_sticking_out_of_the_frame_does_not_crash():
    tall = {"x": 220, "y": -40, "w": 200, "h": 440}  # centred, but taller than the frame
    image = textured()
    image[-40:] = 0  # an unclamped negative start would crop only these dark bottom rows
    assert check_face_quality(image, tall) is None


def test_box_completely_outside_is_off_center():
    assert reason(textured(), {"x": 900, "y": 900, "w": 160, "h": 160}) == "off_center"
