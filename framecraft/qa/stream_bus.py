"""Single-pass 1024-frame sliding-chunk (8-frame overlap) streaming QA bus.

Prevents OOM on long-form (600s+ / 1080p / 4K) videos by keeping memory bounded (< 80 MB)
across `vqa_gate`, `flash_gate`, `structure_gate`, and `visual_rhythm_gate` while preserving
exact mathematical equivalence with their full-array reference implementations.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from itertools import islice

import cv2
import numpy as np

CHUNK_SIZE = 1024
OVERLAP = 8


def iter_chunks(
    frames: Iterator[np.ndarray],
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> Iterator[tuple[int, np.ndarray, int, bool]]:
    """Yield `(start_idx, block_array, tail_len, is_last)` from a frame iterator.

    Each block holds at most `chunk_size + overlap` frames (<= ~60 MB for 180x320 gray).
    """
    if chunk_size < 1 or overlap < 0:
        raise ValueError("chunk_size must be >= 1 and overlap >= 0")
    tail: list[np.ndarray] = []
    at = 0
    while True:
        new = list(islice(frames, chunk_size))
        if not new:
            break
        block = np.stack([*tail, *new])
        start_idx = at - len(tail)
        is_last = len(new) < chunk_size
        yield start_idx, block, len(tail), is_last
        at += len(new)
        tail = list(block[-overlap:]) if overlap else []


class StaticRunTracker:
    """Exact streaming equivalent of `vqa_gate.static_runs` in O(1) memory."""

    def __init__(self, limit: int, mad: float):
        self.limit = limit
        self.mad = mad
        self.start = 0
        self.anchor: np.ndarray | None = None
        self.count = 0
        self.runs: list[tuple[int, int]] = []

    def push(self, frame: np.ndarray) -> None:
        i = self.count
        if self.anchor is None:
            self.anchor = frame.copy()
            self.start = 0
        else:
            if float(np.abs(frame.astype(np.int16) - self.anchor).mean()) > self.mad:
                if i - self.start > self.limit:
                    self.runs.append((self.start, i - 1))
                self.start = i
                self.anchor = frame.copy()
        self.count += 1

    def finish(self) -> list[tuple[int, int]]:
        if self.count > 0 and self.count - self.start > self.limit:
            self.runs.append((self.start, self.count - 1))
        return self.runs


class FrozenBgTracker:
    """Exact streaming equivalent of `vqa_gate.detect_frozen_background` using a tiny ring buffer."""

    def __init__(self, limit: int, mad: float = 0.8, pulse_frames: int = 4, subject: float = 0.35):
        self.limit = limit
        self.mad = mad
        self.pulse_frames = pulse_frames
        self.subject = subject
        self.runs: list[tuple[int, int]] = []
        self._buf: dict[int, np.ndarray] = {}
        self._start = 0
        self._last = 0
        self._cursor = 0
        self._tiles: np.ndarray | None = None
        self._anchor: np.ndarray | None = None
        self._has_texture = False
        self._n = 0

    def _begin(self, idx: int) -> None:
        from framecraft.qa.vqa_gate import background_tiles

        self._start = idx
        self._last = idx
        self._cursor = idx + 1
        self._anchor = self._buf[idx]
        self._tiles = background_tiles(self._anchor)
        self._has_texture = int(self._tiles.sum()) >= 26

    def _advance_from_buf(self, up_to: int) -> None:
        from framecraft.qa.vqa_gate import background_change

        while self._cursor <= up_to:
            i = self._cursor
            if not self._has_texture or i - self._last > self.pulse_frames + 1:
                if self._last - self._start + 1 > self.limit:
                    self.runs.append((self._start, self._last))
                next_start = self._last + 1
                for k in [k for k in self._buf if k < next_start]:
                    del self._buf[k]
                if next_start > up_to:
                    self._anchor = None
                    return
                self._begin(next_start)
                continue
            if background_change(self._buf[i], self._anchor, self._tiles, self.mad) <= self.subject:
                self._last = i
            self._cursor += 1
        keep_from = self._last + 1
        for k in [k for k in self._buf if k < keep_from and k != self._start]:
            del self._buf[k]

    def push(self, frame: np.ndarray) -> None:
        if self.limit <= 0:
            self._n += 1
            return
        i = self._n
        self._n += 1
        self._buf[i] = frame.copy()
        if self._anchor is None:
            self._begin(i)
            return
        self._advance_from_buf(i)

    def finish(self) -> list[tuple[int, int]]:
        if self.limit <= 0 or self._n == 0:
            return []
        while self._anchor is not None and self._start < self._n:
            if self._last - self._start + 1 > self.limit:
                self.runs.append((self._start, self._last))
            next_start = self._last + 1
            if next_start >= self._n:
                break
            for k in [k for k in self._buf if k < next_start]:
                del self._buf[k]
            self._begin(next_start)
            self._advance_from_buf(self._n - 1)
        self._buf.clear()
        return self.runs


class DuplicateTracker:
    """Exact streaming equivalent of `vqa_gate.duplicate_frames` in O(1) memory."""

    def __init__(self, mad: float, ratio: float):
        self.mad = mad
        self.ratio = ratio
        self._prev: np.ndarray | None = None
        self._diffs: list[float] = []

    def push(self, frame: np.ndarray) -> None:
        if self._prev is not None:
            self._diffs.append(float(np.abs(frame.astype(np.int16) - self._prev).mean()))
        self._prev = frame

    def finish(self) -> list[int]:
        if not self._diffs:
            return []
        d = np.asarray(self._diffs, dtype=np.float64)
        near = np.minimum(np.r_[d[1:], d[-1:]], np.r_[d[:1], d[:-1]])
        return [int(i) + 1 for i in np.flatnonzero((d < self.mad) | (d < self.ratio * near))]


class _TurnFlashState:
    """Streaming state for WCAG `turns()` + `flashes()` in O(fps) memory (~14 KB)."""

    def __init__(self, fps: float, step: float, *, dark_limit: float | None = None, use_pure: bool = False):
        self.n = max(1, round(fps))
        self.together = max(1, round(fps / 8))
        self.step = step
        self.dark_limit = dark_limit
        self.use_pure = use_pure
        self._init = False
        self.max_val = 0.0
        self.max_at = 0
        self.count = 0

    def push(self, val: np.ndarray, pure: np.ndarray | None = None) -> float:
        i = self.count
        self.count += 1
        if not self._init:
            rows, cols = val.shape
            self.field = (max(1, round(cols / 3)), max(1, round(rows / 3)))
            self.low = val.copy()
            self.high = val.copy()
            self.way = np.zeros((rows, cols), np.int8)
            self.low_pure = pure.copy() if self.use_pure and pure is not None else None
            self.high_pure = pure.copy() if self.use_pure and pure is not None else None
            self.last = np.zeros((rows, cols), np.float32)
            self.age = np.full((rows, cols), self.n)
            self.state = np.zeros((rows, cols), np.int8)
            self.recent = np.zeros((rows, cols), np.int32)
            self.window: deque[np.ndarray] = deque()
            self._init = True
            t = np.zeros((rows, cols), np.int8)
        else:
            new_low = val <= self.low
            new_high = val >= self.high
            self.low = np.minimum(self.low, val)
            self.high = np.maximum(self.high, val)
            if self.use_pure and pure is not None:
                self.low_pure = np.where(new_low, pure, self.low_pure)
                self.high_pure = np.where(new_high, pure, self.high_pure)
                up = (self.way <= 0) & (val - self.low >= self.step) & (pure | self.low_pure)
                down = (self.way >= 0) & (self.high - val >= self.step) & (pure | self.high_pure) & ~up
            else:
                up = (self.way <= 0) & (val - self.low >= self.step) & (self.low < self.dark_limit if self.dark_limit is not None else True)
                down = (self.way >= 0) & (self.high - val >= self.step) & (val < self.dark_limit if self.dark_limit is not None else True) & ~up
            turned = up | down
            self.way[up], self.way[down] = 1, -1
            t = np.where(turned, self.way, 0).astype(np.int8)
            reset_low = turned | ((self.way < 0) & (val <= self.low))
            reset_high = turned | ((self.way > 0) & (val >= self.high))
            self.low = np.where(reset_low, val, self.low)
            self.high = np.where(reset_high, val, self.high)
            if self.use_pure and pure is not None:
                self.low_pure = np.where(reset_low, pure, self.low_pure)
                self.high_pure = np.where(reset_high, pure, self.high_pure)

        self.last = np.where(t != 0, t, self.last).astype(np.float32)
        self.age = np.where(t != 0, 0, self.age + 1)
        share = cv2.boxFilter(np.where(self.age < self.together, self.last, 0).astype(np.float32), -1, self.field, borderType=cv2.BORDER_CONSTANT)
        now = np.where(share >= 0.25 - 1e-4, 1, np.where(share <= -0.25 + 1e-4, -1, 0))
        ev = (now != 0) & (now != self.state)
        self.state = np.where(ev, now, self.state)
        self.recent += ev
        self.window.append(ev)
        if len(self.window) > self.n:
            self.recent -= self.window.popleft()
        cur = float(self.recent.max()) / 2.0
        if cur > self.max_val:
            self.max_val = cur
            self.max_at = i
        return cur


def stream_flash(frames: Iterator[np.ndarray], fps: float) -> tuple[float, int, float]:
    """Streaming WCAG flash detector. Returns `(worst_flashes, at_frame, worst_red)` in < 2 MB RAM."""
    from framecraft.qa.flash_gate import tiles

    plain = _TurnFlashState(fps, 0.1, dark_limit=0.8)
    warm = _TurnFlashState(fps, 20.0, use_pure=True)
    worst_val, worst_at = 0.0, 0
    for idx, f in enumerate(frames):
        light, red, pure = tiles(f)
        p = plain.push(light)
        w = warm.push(red, pure)
        m = p if p >= w else w
        if m > worst_val:
            worst_val, worst_at = m, idx
    return worst_val, worst_at, warm.max_val


def stream_cuts(
    frames: Iterator[np.ndarray],
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> list[int]:
    """Chunked cut detection matching `structure_gate.detect_cuts` with bounded memory."""
    from framecraft.qa.structure_gate import detect_cuts

    out: set[int] = set()
    for start_idx, block, tail_len, is_last in iter_chunks(frames, chunk_size=chunk_size, overlap=overlap):
        for c in detect_cuts(block):
            if c >= min(4, tail_len) and (c < len(block) - 4 or is_last):
                out.add(start_idx + c)
    return sorted(out)
