"""Offline CPU face detectors: bundled YuNet ONNX (OpenCV 4 & 5, MIT) with OpenCV 4 Haar fallback.

Nothing is downloaded at runtime and nobody is recognised. Models are loaded from in-memory bytes
so Windows non-ASCII paths never break OpenCV C++ file loaders.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, width, height
YUNET_ONNX = Path(__file__).parent / "models" / "face_detection_yunet_2023mar.onnx"


def yunet(*, score_threshold: float = 0.6, nms_threshold: float = 0.3, top_k: int = 5000) -> Callable[[np.ndarray], list[Box]] | None:
    """Bundled YuNet ONNX face detector (works on OpenCV 4.8+ and OpenCV 5.0+, CPU-only, buffer-loaded)."""
    if not hasattr(cv2, "FaceDetectorYN") or not YUNET_ONNX.is_file():
        return None
    raw = YUNET_ONNX.read_bytes()
    try:
        model = cv2.FaceDetectorYN.create("onnx", bytearray(raw), bytearray(), (320, 320), score_threshold, nms_threshold, top_k)
    except Exception:
        return None
    last_size: list[tuple[int, int]] = [(320, 320)]

    def find(image: np.ndarray) -> list[Box]:
        if image is None or image.size == 0:
            return []
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        if bgr.dtype != np.uint8:
            bgr = np.clip(bgr, 0, 255).astype(np.uint8)
        h, w = bgr.shape[:2]
        if w < 16 or h < 16:
            return []
        if last_size[0] != (w, h):
            model.setInputSize((w, h))
            last_size[0] = (w, h)
        _, faces = model.detect(bgr)
        if faces is None or len(faces) == 0:
            return []
        least = max(20, min(w, h) // 16)
        out: list[Box] = []
        for row in faces:
            x, y, bw, bh = int(round(float(row[0]))), int(round(float(row[1]))), int(round(float(row[2]))), int(round(float(row[3])))
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + bw), min(h, y + bh)
            cw, ch = x1 - x0, y1 - y0
            if cw >= least and ch >= least:
                out.append((x0, y0, cw, ch))
        return out

    return find


def haar() -> Callable[[np.ndarray], list[Box]] | None:
    """OpenCV 4 Haar frontal face cascade (BSD). None when this OpenCV build ships no cascade."""
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return None
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")  # OpenCV cannot open a path with CJK characters on Windows, so it gets the text
    model, store = cv2.CascadeClassifier(), cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    if not model.read(store.getFirstTopLevelNode()):
        return None

    def find(gray: np.ndarray) -> list[Box]:
        g = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray
        least = max(24, min(g.shape) // 10)
        return [tuple(int(v) for v in b) for b in model.detectMultiScale(g, 1.1, 6, minSize=(least, least))]

    return find


def detector() -> Callable[[np.ndarray], list[Box]] | None:
    """Best available local face detector: bundled YuNet ONNX first (OpenCV 4 & 5), Haar cascade fallback."""
    return yunet() or haar()


def detector_name() -> str:
    """Human-readable label of the active face detector, or empty string if unavailable."""
    if yunet() is not None:
        return "YuNet ONNX (bundled)"
    if haar() is not None:
        return "Haar cascade (OpenCV)"
    return ""
