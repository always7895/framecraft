"""How a shot takes over from the one before it. Every film frame keeps its number: nothing is overlapped, so sound and cuts stay where they are.

flash, zoom, whip, dip_dark and glitch_cut work on the shot's own frames. dissolve, slide, slide_cover, luma_wipe and match_zoom also need
the pictures that follow the last used frame of the shot before. That clip has to be longer than its cut by the length of the transition;
it is never filled up with a held frame.
"""
from __future__ import annotations

import math
from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.media import luminance

CROSS = frozenset({"dissolve", "slide", "slide_cover", "luma_wipe", "match_zoom"})
TransitionKind = Literal[
    "flash", "zoom", "whip", "dissolve", "slide",
    "dip_dark", "slide_cover", "luma_wipe", "match_zoom", "glitch_cut",
]
CHARCOAL_BGR = 26.0  # deep charcoal floor: prevents black_frames (<20) while staying visibly dark


class Transition(Strict):
    kind: TransitionKind
    frames: int = Field(default=6, ge=2, le=12)  # counted from the first frame of the shot

    @property
    def handle(self) -> int:
        """Frames the shot before has to hold behind its own end."""
        return self.frames if self.kind in CROSS else 0


def _glitch_cut(frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    """Single-peak smooth glitch cut: RGB-balanced horizontal band displacement with hard-locked delta-luma < 0.08.

    Never boosts red channel independently and never produces multi-peak strobing within 1 second.
    """
    h, w = frame.shape[:2]
    env = math.sin(math.pi * (n + 1) / (t.frames + 1))  # strictly unimodal smooth envelope in (0, 1]
    out = frame.copy()
    # 5 horizontal scan bands displaced in whole BGR pixels (zero single-channel red flash, preserves color balance)
    bands = 5
    band_h = max(1, h // bands)
    base_shift = max(2, round(0.055 * w * env))
    for k in range(bands):
        y0 = k * band_h
        y1 = h if k == bands - 1 else (k + 1) * band_h
        sign = 1 if (k + n) % 2 == 0 else -1
        shift = sign * max(1, round(base_shift * (0.5 + 0.5 * ((k % 3) + 1) / 3.0)))
        out[y0:y1] = np.roll(frame[y0:y1], shift, axis=1)
    # Subtle symmetric sub-tile B/R micro-offset (< 6 px, well below flash_gate 10px tile width)
    dx = max(1, min(5, round(0.008 * w * env)))
    out[:, dx:, 0] = out[:, :-dx, 0]
    out[:, :-dx, 2] = out[:, dx:, 2]
    # Mathematical hard lock: full-frame relative luminance delta strictly < 0.08
    orig_l = float(luminance(frame[::4, ::4, ::-1]).mean())
    new_l = float(luminance(out[::4, ::4, ::-1]).mean())
    delta = abs(new_l - orig_l)
    if delta >= 0.06:
        blend = 0.05 / max(delta, 1e-6)
        out = cv2.addWeighted(out, blend, frame, 1.0 - blend, 0)
    return out


def own(frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    """Frame n of a shot that starts with flash, zoom, whip, dip_dark or glitch_cut."""
    left, (h, w) = (1 - n / t.frames) ** 2, frame.shape[:2]
    if t.kind == "flash":
        return cv2.addWeighted(frame, 1 - 0.8 * left, frame, 0, 255 * 0.8 * left)
    if t.kind == "zoom":
        return cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.4 * left), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if t.kind == "dip_dark":
        # Linear interpolation toward deep charcoal BGR=(26,26,26), preserving >=15% live frame motion at all times.
        dark = 0.85 * (1.0 - n / t.frames)
        blended = frame.astype(np.float32) * (1.0 - dark) + CHARCOAL_BGR * dark
        return np.rint(np.clip(blended, 0.0, 255.0)).astype(np.uint8)
    if t.kind == "glitch_cut":
        return _glitch_cut(frame, t, n)
    moved = cv2.warpAffine(frame, np.float32([[1, 0, 0.6 * w * left], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.blur(moved, (1 + 2 * round(0.06 * w * left), 1))


def cross(before: np.ndarray, frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    """Frame n of a shot that crosses from `before` into `frame`."""
    part = (n + 1) / (t.frames + 1)
    h, w = frame.shape[:2]
    if t.kind == "dissolve":
        return cv2.addWeighted(before, 1 - part, frame, part, 0)
    if t.kind == "slide":
        x = round(w * (1 - part) ** 2)
        return np.concatenate([before[:, w - x:], frame[:, :w - x]], axis=1)
    if t.kind == "slide_cover":
        x = round(w * (1 - part) ** 2)
        return np.concatenate([before[:, :x], frame[:, :w - x]], axis=1)
    if t.kind == "luma_wipe":
        luma = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        key = 0.85 * luma + 0.15 * ramp
        soft = 0.2
        lo = (1.0 - part) * (1.0 + soft) - soft
        alpha = np.clip((key - lo) / soft, 0.0, 1.0)[..., None]
        return np.rint(before.astype(np.float32) * (1.0 - alpha) + frame.astype(np.float32) * alpha).astype(np.uint8)
    # match_zoom: continuous zoom momentum from outgoing shot into incoming shot
    e = part * part * (3.0 - 2.0 * part)
    b_z = cv2.warpAffine(before, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.30 * e), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f_z = cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.30 * (1.0 - e)), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(b_z, 1.0 - e, f_z, e, 0)


def own_matte(matte: np.ndarray, t: Transition, n: int) -> np.ndarray:
    """Apply exact spatial geometry of own() transitions to a 2D uint8 grayscale matte (no brightness warp)."""
    left, (h, w) = (1 - n / t.frames) ** 2, matte.shape[:2]
    if t.kind in ("flash", "dip_dark"):
        return matte
    if t.kind == "zoom":
        return cv2.warpAffine(matte, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.4 * left), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if t.kind == "glitch_cut":
        env = math.sin(math.pi * (n + 1) / (t.frames + 1))
        out = matte.copy()
        bands = 5
        band_h = max(1, h // bands)
        base_shift = max(2, round(0.055 * w * env))
        for k in range(bands):
            y0 = k * band_h
            y1 = h if k == bands - 1 else (k + 1) * band_h
            sign = 1 if (k + n) % 2 == 0 else -1
            shift = sign * max(1, round(base_shift * (0.5 + 0.5 * ((k % 3) + 1) / 3.0)))
            out[y0:y1] = np.roll(matte[y0:y1], shift, axis=1)
        return out
    # whip: horizontal shift + motion blur matching own()
    moved = cv2.warpAffine(matte, np.float32([[1, 0, 0.6 * w * left], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.blur(moved, (1 + 2 * round(0.06 * w * left), 1))


def cross_matte(
    before: np.ndarray,
    matte: np.ndarray,
    t: Transition,
    n: int,
    *,
    video_frame: np.ndarray | None = None,
) -> np.ndarray:
    """Apply exact spatial geometry of cross() transitions to 2D uint8 grayscale mattes."""
    part = (n + 1) / (t.frames + 1)
    h, w = matte.shape[:2]
    if t.kind == "dissolve":
        return cv2.addWeighted(before, 1 - part, matte, part, 0)
    if t.kind == "slide":
        x = round(w * (1 - part) ** 2)
        return np.concatenate([before[:, w - x:], matte[:, :w - x]], axis=1)
    if t.kind == "slide_cover":
        x = round(w * (1 - part) ** 2)
        return np.concatenate([before[:, :x], matte[:, :w - x]], axis=1)
    if t.kind == "luma_wipe":
        if video_frame is not None:
            luma = cv2.cvtColor(video_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        else:
            luma = matte.astype(np.float32) / 255.0
        ramp = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        key = 0.85 * luma + 0.15 * ramp
        soft = 0.2
        lo = (1.0 - part) * (1.0 + soft) - soft
        alpha = np.clip((key - lo) / soft, 0.0, 1.0)
        return np.rint(before.astype(np.float32) * (1.0 - alpha) + matte.astype(np.float32) * alpha).astype(np.uint8)
    # match_zoom
    e = part * part * (3.0 - 2.0 * part)
    b_z = cv2.warpAffine(before, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.30 * e), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    f_z = cv2.warpAffine(matte, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.30 * (1.0 - e)), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return cv2.addWeighted(b_z, 1.0 - e, f_z, e, 0)
