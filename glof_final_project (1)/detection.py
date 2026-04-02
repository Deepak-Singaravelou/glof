from typing import Optional, Dict, Any
import numpy as np
import cv2
from PIL import Image

from utils import pil_to_cv, overlay_mask, image_bytes_from_pil, ensure_uint8

_ULT_OK = False
_MODEL = None


# ---------------- YOLO LOAD ----------------
def _try_load_ultralytics():
    global _ULT_OK, _MODEL
    if _ULT_OK:
        return _MODEL
    try:
        from ultralytics import YOLO
        for w in ["yolo11n-seg.pt", "yolov8n-seg.pt"]:
            try:
                _MODEL = YOLO(w)
                _ULT_OK = True
                break
            except Exception:
                continue
    except Exception:
        _ULT_OK = False
        _MODEL = None
    return _MODEL


# ---------------- YOLO SEGMENT ----------------
def _yolo_segment(image: Image.Image) -> Optional[np.ndarray]:
    model = _try_load_ultralytics()
    if not model:
        return None

    results = model.predict(source=np.array(image), verbose=False)

    if not results or results[0].masks is None:
        return None

    masks = results[0].masks.data.cpu().numpy()
    if masks.size == 0:
        return None

    combined = (np.max(masks, axis=0) > 0.5).astype(np.uint8)
    return combined


# ---------------- IMPROVED CV SEGMENT ----------------
def _cv_fallback_segment(image: Image.Image) -> np.ndarray:
    cv = pil_to_cv(image)

    # Convert to HSV
    hsv = cv2.cvtColor(cv, cv2.COLOR_BGR2HSV)

    # -------- Snow / Ice detection (white regions) --------
    lower_white = np.array([0, 0, 180])
    upper_white = np.array([180, 60, 255])
    snow_mask = cv2.inRange(hsv, lower_white, upper_white)

    # -------- Water detection (blue glacial lakes) --------
    lower_blue = np.array([90, 50, 50])
    upper_blue = np.array([140, 255, 255])
    water_mask = cv2.inRange(hsv, lower_blue, upper_blue)

    # Combine both
    mask = cv2.bitwise_or(snow_mask, water_mask)

    # -------- Remove noise --------
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    return (mask > 0).astype(np.uint8)


# ---------------- MAIN PROCESS ----------------
def process_image(image: Image.Image) -> Dict[str, Any]:
    w, h = image.size

    # Try YOLO
    mask = _yolo_segment(image)
    method = "yolo" if mask is not None else "opencv"

    # Fallback
    if mask is None:
        mask = _cv_fallback_segment(image)

    # -------- FIX SIZE MISMATCH --------
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # -------- AREA --------
    area_px = int(mask.sum())
    area_ratio = float(area_px / (w * h))

    # -------- OVERLAY --------
    base = np.array(image)
    overlay = overlay_mask(base, mask.astype(bool), alpha=0.5)

    overlay_pil = Image.fromarray(ensure_uint8(overlay))
    overlay_png = image_bytes_from_pil(overlay_pil, fmt="PNG")

    return {
        "width": w,
        "height": h,
        "mask_area_px": area_px,
        "mask_area_ratio": area_ratio,
        "overlay_png": overlay_png,
        "method": method
    }