"""Single-pass 1024-frame sliding-chunk (8-frame overlap) streaming QA bus.

Prevents OOM on long-form (600s+ / 1080p / 4K) videos by keeping memory bounded (< 80 MB)
across `vqa_gate`, `flash_gate`, `structure_gate`, and `visual_rhythm_gate` while preserving
exact mathematical equivalence with their full-array reference implementations.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterator
from itertools import islice

import cv2
import numpy as np

CHUNK_SIZE = 1024
OVERLAP = 8

CardMaskBox = tuple[int, int, int, tuple[int, int, int, int], tuple[int, int, int, int]]


def flat_tile_share(gray: np.ndarray, *, tile: int = 8, max_var: float = 4.0) -> float:
    """Share of non-overlapping 8x8 tiles whose pixel variance is <= max_var."""
    h, w = gray.shape[:2]
    th, tw = h // tile, w // tile
    if th == 0 or tw == 0:
        return 0.0
    blocks = gray[:th * tile, :tw * tile].reshape(th, tile, tw, tile).astype(np.float32)
    mean = blocks.mean(axis=(1, 3))
    var = (blocks * blocks).mean(axis=(1, 3)) - mean * mean
    return float((var <= max_var).mean())


def build_card_masks(
    timeline,
    width: int,
    height: int,
    *,
    crop_y: tuple[int, int] | None = None,
    font: str | None = None,
) -> list[CardMaskBox]:
    """Build lightweight card glyph bounding boxes in analysis coordinates (width, height).

    Masks ONLY `layer.lines` glyph bboxes + `rim + stroke` (+ `shift` while `i < card.settled`)
    and NEVER `layer.crop` / `edge_band`.
    """
    if timeline is None or not getattr(timeline, "cards", ()):
        return []
    from reelforge.post.master_assembler import CardLayer, captions

    sx = width / max(1, timeline.width)
    sy = height / max(1, timeline.height)
    cy0, cy1 = crop_y if crop_y is not None else (0, height)
    out_h = max(1, cy1 - cy0)
    boxes: list[CardMaskBox] = []
    for card in timeline.cards:
        if card.mode == "karaoke" and (not card.words or not card.words.is_file()):
            continue
        for part, words in captions(card, timeline.fps):
            layer = CardLayer(part, timeline, font, words)
            margin = layer.rim + layer.stroke
            for lx0, ly0, lx1, ly1 in layer.lines:
                ax0 = max(0, int(math.floor((lx0 - margin) * sx)))
                ay0 = max(0, int(math.floor((ly0 - margin) * sy)) - cy0)
                ax1 = min(width, int(math.ceil((lx1 + margin) * sx)))
                ay1 = min(out_h, int(math.ceil((ly1 + margin) * sy)) - cy0)
                rise_ay1 = min(out_h, int(math.ceil((ly1 + margin + layer.shift) * sy)) - cy0)
                if ax1 > ax0 and rise_ay1 > ay0:
                    boxes.append((part.first, part.last, part.settled, (ax0, ay0, ax1, max(ay0, ay1)), (ax0, ay0, ax1, rise_ay1)))
    return boxes


def card_mask_for_frames(boxes: list[CardMaskBox], shape: tuple[int, int], *indices: int) -> np.ndarray:
    """Boolean mask (True inside card glyph bboxes) for the union of active cards at `indices`."""
    mask = np.zeros(shape, dtype=bool)
    if not boxes:
        return mask
    for first, last, settled, settled_box, rise_box in boxes:
        for idx in indices:
            if first <= idx <= last:
                x0, y0, x1, y1 = rise_box if idx < settled else settled_box
                if x1 > x0 and y1 > y0:
                    mask[y0:y1, x0:x1] = True
    return mask


def sparse_active_motion(
    frame: np.ndarray,
    anchor: np.ndarray,
    *,
    mad_thresh: float,
    card_mask: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Style-aware motion test: standard MAD on textured footage, active-stroke motion on sparse canvases.

    Sparse-canvas mode activates ONLY when flat_tile_share(8x8 var <= 4.0) >= 0.80 on both frames.
    Returns `(is_moving, effective_motion_score)`.
    """
    if flat_tile_share(frame) < 0.80 or flat_tile_share(anchor) < 0.80:
        diff = np.abs(frame.astype(np.int16) - anchor.astype(np.int16))
        if card_mask is not None:
            outside = ~card_mask
            if not outside.any():
                return False, 0.0
            mad = float(diff[outside].mean())
        else:
            mad = float(diff.mean())
        return mad > mad_thresh, mad

    diff = np.abs(frame.astype(np.int16) - anchor.astype(np.int16))
    if card_mask is not None:
        outside = ~card_mask
        if not outside.any():
            return False, 0.0
        vals = diff[outside]
        out_mad = float(vals.mean())
        active_px = int((vals >= 12).sum())
        k = max(1, vals.size // 50)
        top2_mean = float(np.partition(vals, vals.size - k)[-k:].mean())
        stroke_moving = active_px >= 200 and top2_mean > 12.0
        moving = stroke_moving or (out_mad > mad_thresh)
        eff = max(out_mad, mad_thresh + 0.5) if stroke_moving else out_mad
        return moving, eff

    # Without Timeline: reject subtitle-only motion confined to <= 2 horizontal bands on dead sparse canvases
    active_mask = diff >= 12
    active_px = int(active_mask.sum())
    flat = diff.ravel()
    k = max(1, flat.size // 50)
    top2_mean = float(np.partition(flat, flat.size - k)[-k:].mean())
    bands = np.array_split(active_mask, 12, axis=0)
    counts = [int(b.sum()) for b in bands]
    best_pair_idx = max(range(11), key=lambda j: counts[j] + counts[j + 1])
    rem_after_top2_adj = active_px - (counts[best_pair_idx] + counts[best_pair_idx + 1])
    band_min = max(20, int(0.12 * active_px))
    active_bands = sum(1 for c in counts if c >= band_min)
    spread_ok = (active_bands >= 3) or (rem_after_top2_adj >= 120)
    if active_px >= 200 and top2_mean > 12.0 and spread_ok:
        mad = float(flat.mean())
        return True, max(mad, mad_thresh + 0.5)
    if active_px > 0 and not spread_ok:
        diff_bands = np.array_split(diff, 12, axis=0)
        outside_parts = [b[b < 12] for j, b in enumerate(diff_bands) if j not in (best_pair_idx, best_pair_idx + 1)]
        out_mad = float(sum(float(b.sum()) for b in outside_parts) / max(1, sum(b.size for b in outside_parts)))
        return out_mad > mad_thresh, out_mad
    mad = float(flat.mean())
    return mad > mad_thresh, mad


def filter_cadence_duplicates(
    raw_dups: list[int],
    cadence_spans: list[tuple[int, int, int]] | None,
) -> list[int]:
    """Allow up to k - 1 consecutive hold frames in cuts with cadence k in {2, 3}.

    >= k consecutive hold frames remain flagged as duplicate_frames defects.
    """
    if not raw_dups or not cadence_spans:
        return raw_dups

    def cut_info(idx: int) -> tuple[int, int]:
        for ci, (a, b, k) in enumerate(cadence_spans):
            if a <= idx <= b:
                return ci, k
        return -1, 1

    out: list[int] = []
    prev_i = -2
    prev_ci = -999
    run = 0
    for i in raw_dups:
        ci, k = cut_info(i)
        if i == prev_i + 1 and ci == prev_ci:
            run += 1
        else:
            run = 1
        prev_i, prev_ci = i, ci
        if run >= k:
            out.append(i)
    return out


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
    """Exact streaming equivalent of `vqa_gate.static_runs` in O(1) memory, with sparse-canvas stroke motion support."""

    def __init__(self, limit: int, mad: float, *, card_boxes: list[CardMaskBox] | None = None):
        self.limit = limit
        self.mad = mad
        self.card_boxes = card_boxes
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
            cm = card_mask_for_frames(self.card_boxes, frame.shape, i, self.start) if self.card_boxes is not None else None
            moving, _ = sparse_active_motion(frame, self.anchor, mad_thresh=self.mad, card_mask=cm)
            if moving:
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
        from reelforge.qa.vqa_gate import background_tiles

        self._start = idx
        self._last = idx
        self._cursor = idx + 1
        self._anchor = self._buf[idx]
        self._tiles = background_tiles(self._anchor)
        self._has_texture = int(self._tiles.sum()) >= 26

    def _advance_from_buf(self, up_to: int) -> None:
        from reelforge.qa.vqa_gate import background_change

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

    def __init__(self, mad: float, ratio: float, *, card_boxes: list[CardMaskBox] | None = None):
        self.mad = mad
        self.ratio = ratio
        self.card_boxes = card_boxes
        self._prev: np.ndarray | None = None
        self._diffs: list[float] = []
        self._count = 0

    def push(self, frame: np.ndarray) -> None:
        idx = self._count
        if self._prev is not None:
            diff = np.abs(frame.astype(np.int16) - self._prev.astype(np.int16))
            if self.card_boxes:
                cm = card_mask_for_frames(self.card_boxes, frame.shape, idx, idx - 1)
                outside = ~cm
                d_val = float(diff[outside].mean()) if outside.any() else 0.0
            else:
                d_val = float(diff.mean())
            self._diffs.append(d_val)
        self._prev = frame
        self._count += 1

    def finish(self, *, cadence_spans: list[tuple[int, int, int]] | None = None) -> list[int]:
        if not self._diffs:
            return []
        d = np.asarray(self._diffs, dtype=np.float64)
        near = np.minimum(np.r_[d[1:], d[-1:]], np.r_[d[:1], d[:-1]])
        raw = [int(i) + 1 for i in np.flatnonzero((d < self.mad) | (d < self.ratio * near))]
        return filter_cadence_duplicates(raw, cadence_spans)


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
    from reelforge.qa.flash_gate import tiles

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
    from reelforge.qa.structure_gate import detect_cuts

    out: set[int] = set()
    for start_idx, block, tail_len, is_last in iter_chunks(frames, chunk_size=chunk_size, overlap=overlap):
        for c in detect_cuts(block):
            if c >= min(4, tail_len) and (c < len(block) - 4 or is_last):
                out.add(start_idx + c)
    return sorted(out)
