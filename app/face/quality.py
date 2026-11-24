"""Is a registration frame good enough to be taken automatically? (Pure numpy/OpenCV.)

Only things the face box lets us measure are checked: size, position, brightness, sharpness.
Head direction, smile and glasses are NOT checked; the opencv detector gives no landmarks for that.

The limits below are loose starting values, not evaluation results. Adjust them here if automatic
capture turns out too strict or too lenient with the real webcam.
"""

import cv2
import numpy as np

MIN_FACE_WIDTH = 0.12  # face width / frame width
MAX_FACE_WIDTH = 0.50
MAX_OFFSET_X = 0.18  # distance of the face centre from the frame centre, as a share of width / height
MAX_OFFSET_Y = 0.25
MIN_BRIGHTNESS = 50.0  # mean grey value (0-255) inside the face box
MAX_BRIGHTNESS = 215.0
MIN_SHARPNESS = 20.0  # variance of the Laplacian on the face scaled to SHARPNESS_SIZE
SHARPNESS_SIZE = 160


def check_face_quality(image: np.ndarray, area: dict) -> tuple[str, str] | None:
    """Return (reason, message for the user) if the frame should not be taken, or None if it is fine."""
    height, width = image.shape[:2]
    x, y, w, h = area["x"], area["y"], area["w"], area["h"]

    if w < MIN_FACE_WIDTH * width:
        return "face_too_small", "Mendekat sedikit ke kamera."
    if w > MAX_FACE_WIDTH * width:
        return "face_too_large", "Mundur sedikit dari kamera."
    if abs((x + w / 2) / width - 0.5) > MAX_OFFSET_X or abs((y + h / 2) / height - 0.5) > MAX_OFFSET_Y:
        return "off_center", "Geser wajah ke tengah oval."

    # the detector's box may stick out of the frame, so clamp it before cropping
    crop = image[max(0, y) : min(height, y + h), max(0, x) : min(width, x + w)]
    if crop.size == 0:
        return "off_center", "Geser wajah ke tengah oval."
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    brightness = float(gray.mean())
    if brightness < MIN_BRIGHTNESS:
        return "too_dark", "Kurang cahaya. Hadapkan wajah ke sumber cahaya."
    if brightness > MAX_BRIGHTNESS:
        return "too_bright", "Terlalu terang. Kurangi cahaya yang langsung mengenai wajah."

    # a fixed size makes the sharpness value comparable between near and far faces
    scaled = cv2.resize(gray, (SHARPNESS_SIZE, SHARPNESS_SIZE), interpolation=cv2.INTER_AREA)
    if float(cv2.Laplacian(scaled, cv2.CV_64F).var()) < MIN_SHARPNESS:
        return "blurry", "Gambar buram. Diam sebentar."
    return None
