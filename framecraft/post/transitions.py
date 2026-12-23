"""How a shot takes over from the one before it. Every film frame keeps its number: nothing is overlapped, so sound and cuts stay where they are.

flash, zoom and whip work on the shot's own frames. dissolve and slide also need the pictures that follow the last used frame of the shot
before. That clip has to be longer than its cut by the length of the transition; it is never filled up with a held frame.
"""
from __future__ import annotations

from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from framecraft.backends.base import Strict

CROSS = frozenset({"dissolve", "slide"})


class Transition(Strict):
    kind: Literal["flash", "zoom", "whip", "dissolve", "slide"]
    frames: int = Field(default=6, ge=2, le=12)  # counted from the first frame of the shot

    @property
    def handle(self) -> int:
        """Frames the shot before has to hold behind its own end."""
        return self.frames if self.kind in CROSS else 0


def own(frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    """Frame n of a shot that starts with flash, zoom or whip."""
    left, (h, w) = (1 - n / t.frames) ** 2, frame.shape[:2]
    if t.kind == "flash":
        return cv2.addWeighted(frame, 1 - 0.8 * left, frame, 0, 255 * 0.8 * left)
    if t.kind == "zoom":
        return cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.4 * left), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 0.6 * w * left], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.blur(moved, (1 + 2 * round(0.06 * w * left), 1))


def cross(before: np.ndarray, frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    """Frame n of a shot that dissolves or slides in. before: the frame the old clip would show now."""
    part, w = (n + 1) / (t.frames + 1), frame.shape[1]
    if t.kind == "dissolve":
        return cv2.addWeighted(before, 1 - part, frame, part, 0)
    x = round(w * (1 - part) ** 2)
    return np.concatenate([before[:, w - x:], frame[:, :w - x]], axis=1)
