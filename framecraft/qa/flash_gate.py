"""FLASH_LIMIT: pictures that flash more than three times in one second can trigger seizures (WCAG 2.3.1).

A flash is a pair of opposite changes of relative luminance by 0.1 or more, with the darker picture below 0.80, or a pair of changes to and from
a saturated red. The picture is averaged in tiles first, so moving texture does not count. A turn counts when, within an eighth of a second, a
quarter of some field of a third of the width and height goes the same way: WCAG asks for flashes that happen together, not for a light that
wanders. This follows the definition for a film that fills the screen; it is not a medical certificate.
"""
from __future__ import annotations

import cv2
import numpy as np

from framecraft.media import decode, probe

SMALL = (180, 320)  # short side, long side
TILE = 10
MAX_FLASHES = 3
AREA = 0.25
_LINEAR = np.where((_x := np.arange(256) / 255) <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def tiles(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(luminance, redness, is saturated red) per tile. redness is (R - G - B) * 320 as in WCAG, never below 0."""
    h, w = frame_bgr.shape[:2]
    b, g, r = cv2.split(cv2.resize(_LINEAR[frame_bgr], (w // TILE, h // TILE), interpolation=cv2.INTER_AREA))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b, np.maximum(r - g - b, 0) * 320, r >= 0.8 * (r + g + b + 1e-6)


def turns(x: np.ndarray, step: float, counts, *, pure: np.ndarray | None = None) -> np.ndarray:
    """1 on the frame where a tile completes a rise of at least `step` after a fall, -1 for a fall after a rise, else 0.
    x: (frames, rows, columns). counts(i, darker): which of these changes matter.
    pure: optional boolean mask of saturated-red frames; when given, a turn counts only if either extreme frame is pure."""
    out = np.zeros(x.shape, np.int8)
    low, high = x[0].copy(), x[0].copy()  # extremes since the last turn
    way = np.zeros(x.shape[1:], np.int8)
    low_pure = pure[0].copy() if pure is not None else None
    high_pure = pure[0].copy() if pure is not None else None
    for i in range(1, len(x)):
        v = x[i]
        new_low = v <= low
        new_high = v >= high
        low, high = np.minimum(low, v), np.maximum(high, v)
        if pure is not None:
            p = pure[i]
            low_pure = np.where(new_low, p, low_pure)
            high_pure = np.where(new_high, p, high_pure)
            up = (way <= 0) & (v - low >= step) & (p | low_pure) & counts(i, low)
            down = (way >= 0) & (high - v >= step) & (p | high_pure) & counts(i, v) & ~up
        else:
            up = (way <= 0) & (v - low >= step) & counts(i, low)
            down = (way >= 0) & (high - v >= step) & counts(i, v) & ~up
        turned = up | down
        way[up], way[down] = 1, -1
        out[i] = np.where(turned, way, 0)
        # after a turn the search for the next extreme starts here. Going on in the same direction moves that extreme along
        reset_low = turned | ((way < 0) & (v <= low))
        reset_high = turned | ((way > 0) & (v >= high))
        low, high = np.where(reset_low, v, low), np.where(reset_high, v, high)
        if pure is not None:
            low_pure = np.where(reset_low, p, low_pure)
            high_pure = np.where(reset_high, p, high_pure)
    return out


def flashes(turned: np.ndarray, fps: float) -> np.ndarray:
    """For every frame the flashes of the worst field in the second that ends there. Two turns are one flash."""
    n, together, (rows, columns) = max(1, round(fps)), max(1, round(fps / 8)), turned.shape[1:]
    field = (max(1, round(columns / 3)), max(1, round(rows / 3)))
    last, age, state = np.zeros((rows, columns), np.float32), np.full((rows, columns), n), np.zeros((rows, columns), np.int8)
    events, out = np.zeros(turned.shape, bool), np.zeros(len(turned))
    recent = np.zeros((rows, columns), np.int32)
    for i, t in enumerate(turned):
        last, age = np.where(t != 0, t, last).astype(np.float32), np.where(t != 0, 0, age + 1)
        share = cv2.boxFilter(np.where(age < together, last, 0).astype(np.float32), -1, field, borderType=cv2.BORDER_CONSTANT)
        now = np.where(share >= AREA - 1e-4, 1, np.where(share <= -AREA + 1e-4, -1, 0))
        events[i] = (now != 0) & (now != state)
        state = np.where(events[i], now, state)
        recent += events[i]
        if i >= n:
            recent -= events[i - n]
        out[i] = recent.max() / 2
    return out


def run_gate(video, info: dict | None = None) -> dict:
    info = info or probe(video)
    num, den = map(int, info["fps"].split("/"))
    parts = [tiles(f) for f in decode(video, *(SMALL if info["width"] <= info["height"] else SMALL[::-1]))]
    light, red, pure = (np.stack(x) for x in zip(*parts))
    plain = flashes(turns(light, 0.1, lambda i, dark: dark < 0.8), num / den)
    # one of the two extreme pictures has to be a saturated red (tracked across arbitrary fps, not a fixed frame lookback)
    warm = flashes(turns(red, 20, lambda i, dark: True, pure=pure), num / den)
    worst = np.maximum(plain, warm)
    at = int(worst.argmax())
    most = float(worst[at])
    fails = [f"FLASH_LIMIT: {most:g} flashes in the second that ends at {at * den / num:.2f} s, maximum {MAX_FLASHES} (WCAG 2.3.1)"] if most > MAX_FLASHES else []
    return {"most_in_one_second": most, "red": float(warm.max()), "limit": MAX_FLASHES, "fails": fails}
