"""The frontal face detector that comes with OpenCV 4 (Haar cascade, BSD licence). Nothing is downloaded and nobody is recognised."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, width, height


def haar() -> Callable[[np.ndarray], list[Box]] | None:
    """A function from a gray picture to face boxes. None when this OpenCV has no cascade: OpenCV 5 moved it out of the main package."""
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not hasattr(cv2, "CascadeClassifier") or not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")  # OpenCV cannot open a path with CJK characters on Windows, so it gets the text
    model, store = cv2.CascadeClassifier(), cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    if not model.read(store.getFirstTopLevelNode()):
        return None

    def find(gray: np.ndarray) -> list[Box]:
        least = max(24, min(gray.shape) // 10)
        return [tuple(int(v) for v in b) for b in model.detectMultiScale(gray, 1.1, 6, minSize=(least, least))]

    return find
