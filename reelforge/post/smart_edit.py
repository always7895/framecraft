"""Honest edit helpers: beat-snapped cuts respecting transition handles, and edge-only dead-frame trimming.

Never modifies cuts with `camera="locked"`, never drops frames in the middle of a clip or voiceover,
and always preserves frame conservation and transition handle constraints.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from reelforge.clip import beatsync
from reelforge.media import decode, probe
from reelforge.pipeline.timing import ShotTime
from reelforge.post.master_assembler import Cut, Timeline
from reelforge.qa.vqa_gate import SMALL


def snap_cuts_to_beats(
    cuts: Sequence[Cut],
    beats: Sequence[float],
    *,
    fps: int = 24,
    max_shift_s: float = 0.25,
    min_cut_s: float = 0.5,
    source_frames: dict[str, int] | None = None,
) -> tuple[Cut, ...]:
    """Move cut boundaries onto beats while respecting transition lengths, cross-shot handles, and min cut length."""
    if not cuts:
        raise ValueError("cuts cannot be empty")
    if min_cut_s <= 0 or fps <= 0:
        raise ValueError("min_cut_s and fps must be positive")
    shots = [ShotTime(id=c.id, first=c.first, last=c.last) for c in cuts]
    min_base = max(1, round(min_cut_s * fps))
    min_f: list[int] = []
    max_f: list[int] = []
    total = cuts[-1].last + 1
    for k, c in enumerate(cuts):
        t_need = c.transition.frames if c.transition else 1
        min_f.append(max(min_base, t_need))
        handle = cuts[k + 1].transition.handle if k + 1 < len(cuts) and cuts[k + 1].transition else 0
        if source_frames and c.id in source_frames:
            avail = source_frames[c.id] - c.trim - handle
            if avail < min_f[-1]:
                raise ValueError(f"{c.id}: source has only {avail} usable frames after trim/handle, need {min_f[-1]}")
            max_f.append(avail)
        else:
            max_f.append(total)
    snapped = beatsync.snap_cuts_to_beats(shots, beats, max_shift_s=max_shift_s, fps=fps, min_frames=min_f, max_frames=max_f)
    return tuple(c.model_copy(update={"first": s.first, "last": s.last}) for c, s in zip(cuts, snapped))


def _edge_dead_counts(video, trim: int, count: int, width: int, height: int, mad: float, max_trim: int) -> tuple[int, int]:
    """Count leading and trailing static frames inside [trim, trim + count)."""
    if count <= 2 or max_trim <= 0:
        return 0, 0
    size = SMALL if width <= height else SMALL[::-1]
    frames = list(decode(video, *size, gray=True, start=trim, count=count))
    if len(frames) <= 2:
        return 0, 0
    lead = 0
    while lead < max_trim and lead + 1 < len(frames) - 1:
        if float(np.abs(frames[lead + 1].astype(np.int16) - frames[lead]).mean()) <= mad:
            lead += 1
        else:
            break
    trail = 0
    while trail < max_trim and (len(frames) - 1 - trail) > lead + 1:
        idx = len(frames) - 1 - trail
        if float(np.abs(frames[idx].astype(np.int16) - frames[idx - 1]).mean()) <= mad:
            trail += 1
        else:
            break
    return lead, trail


def trim_dead_edges(
    tl: Timeline,
    *,
    static_mad: float = 0.6,
    max_trim_s: float = 1.0,
    voice_spans: Sequence[tuple[float, float]] = (),
) -> tuple[Timeline, list[dict]]:
    """Honest dead-edge trimmer: trims ONLY static leading/trailing frames of moving cuts.

    Hard invariants:
      - Cuts with `camera == "locked"` are NEVER modified.
      - Mid-cut frames are NEVER dropped (zero jump-cut distortion or voiceover desync).
      - Edges overlapped by `voice_spans` (in seconds) are NEVER trimmed.
      - Minimum remaining length honors `transition.frames` and at least 1 frame.
    """
    max_trim = max(0, round(max_trim_s * tl.fps))
    voice_frames = [(int(a * tl.fps), int(b * tl.fps)) for a, b in voice_spans]
    new_cuts: list[Cut] = []
    report: list[dict] = []
    at = 0
    for k, c in enumerate(tl.cuts):
        handle = tl.handle(k)
        if c.camera == "locked":
            nc = c.model_copy(update={"first": at, "last": at + c.frames - 1})
            new_cuts.append(nc)
            report.append({"id": c.id, "skipped": "camera=locked", "trimmed_head": 0, "trimmed_tail": 0})
            at += c.frames
            continue
        if not c.source.is_file():
            raise FileNotFoundError(f"{c.id}: missing source {c.source}")
        info = probe(c.source)
        lead, trail = _edge_dead_counts(c.source, c.trim, c.frames, info["width"], info["height"], static_mad, max_trim)
        # Never trim an edge covered by voiceover
        if any(a <= c.first < b or a < c.first + lead <= b for a, b in voice_frames):
            lead = 0
        if any(a <= c.last < b or a <= c.last - trail < b for a, b in voice_frames):
            trail = 0
        # Keep handle intact behind the end if the next cut has a cross-shot transition (trimming tail gives MORE handle, never less)
        min_keep = max(1, c.transition.frames if c.transition else 1)
        if c.frames - lead - trail < min_keep:
            allow = max(0, c.frames - min_keep)
            lead = min(lead, allow)
            trail = min(trail, allow - lead)
        keep = c.frames - lead - trail
        # Ensure source still holds trim + lead + keep + handle
        if c.trim + lead + keep + handle > info["frames"]:
            lead = 0
            keep = c.frames - trail
        nc = c.model_copy(update={"first": at, "last": at + keep - 1, "trim": c.trim + lead})
        new_cuts.append(nc)
        report.append({"id": c.id, "skipped": "", "trimmed_head": lead, "trimmed_tail": trail})
        at += keep
    # Clamp cards safely to the new total_frames if any card extended to the old end
    cards = []
    for card in tl.cards:
        if card.first >= at:
            continue
        last = min(card.last, at - 1)
        if card.settled <= last:
            cards.append(card.model_copy(update={"last": last}))
    chapters = tuple(ch for ch in tl.chapters if ch.start_s < at / tl.fps)
    out_tl = tl.model_copy(update={"cuts": tuple(new_cuts), "cards": tuple(cards), "chapters": chapters, "total_frames": at})
    return Timeline.model_validate(out_tl.model_dump(mode="json")), report


def _motion_peak_window(video, start: int, count: int, width: int, height: int) -> int:
    """Return 0-indexed frame inside `[start, start + count)` of `video` with highest inter-frame motion energy."""
    if count <= 2:
        return start
    size = SMALL if width <= height else SMALL[::-1]
    prev = None
    best_i, best_e = 0, -1.0
    for i, gray in enumerate(decode(video, *size, gray=True, start=start, count=count)):
        if prev is not None:
            e = float(np.abs(gray.astype(np.int16) - prev).mean())
            if e > best_e:
                best_e, best_i = e, i
        prev = gray
    return start + best_i


def align_peaks_to_beats(
    tl: Timeline,
    beats: beatsync.Beats | Sequence[float],
    *,
    voice_spans: Sequence[tuple[float, float]] = (),
    max_shift_s: float = 0.5,
) -> tuple[Timeline, list[dict]]:
    """Slide Cut.trim within source headroom so each cut's visual action peak lands on an internal drop/downbeat.

    Hard invariants:
      - Shot order, cut boundaries (`first`, `last`), and `total_frames` NEVER change.
      - Cuts with `camera == "locked"` or overlapped by `voice_spans` are NEVER shifted.
      - Transition handles (`trim + frames + handle <= source_frames`) stay conserved.
      - Same-source clips NEVER overlap (`replays frames of ...` cannot occur).
    """
    if isinstance(beats, beatsync.Beats):
        anchors = sorted(set(beats.drops or beats.downbeats or beats.beats))
    else:
        anchors = sorted(set(float(b) for b in beats))
    if not anchors:
        return tl, []
    anchor_frames = [round(b * tl.fps) for b in anchors]
    voice_frames = [(int(a * tl.fps), int(b * tl.fps)) for a, b in voice_spans]
    max_shift_f = max(0, round(max_shift_s * tl.fps))

    # Track occupied source frame spans per resolved source file so we never create same-source overlap
    occupied: dict[str, list[tuple[int, int, int]]] = {}
    for k, c in enumerate(tl.cuts):
        key = str(c.source.resolve())
        occupied.setdefault(key, []).append((k, c.trim, c.trim + c.frames + tl.handle(k)))

    info_cache: dict[str, dict] = {}
    new_cuts: list[Cut] = []
    report: list[dict] = []

    for k, c in enumerate(tl.cuts):
        handle = tl.handle(k)
        if c.camera == "locked" or any(a < c.last + 1 and c.first < b for a, b in voice_frames):
            new_cuts.append(c)
            report.append({"id": c.id, "shifted": 0, "skipped": "locked_or_voice"})
            continue
        if not c.source.is_file():
            new_cuts.append(c)
            report.append({"id": c.id, "shifted": 0, "skipped": "missing_source"})
            continue
        # Find beat anchors inside this cut before decoding video frames
        in_cut = [af for af in anchor_frames if c.first <= af <= c.last]
        if not in_cut or max_shift_f == 0:
            new_cuts.append(c)
            report.append({"id": c.id, "shifted": 0, "skipped": "no_anchor"})
            continue
        key = str(c.source.resolve())
        if key not in info_cache:
            info_cache[key] = probe(c.source)
        info = info_cache[key]
        src_frames = int(info["frames"])
        win_start = max(0, c.trim - max_shift_f)
        win_end = min(src_frames, c.trim + c.frames + max_shift_f)
        peak_f = _motion_peak_window(c.source, win_start, max(1, win_end - win_start), info["width"], info["height"])
        best_af = min(in_cut, key=lambda af: abs((peak_f - (af - c.first)) - c.trim))
        target_offset = best_af - c.first
        want_trim = peak_f - target_offset
        delta = max(-max_shift_f, min(max_shift_f, want_trim - c.trim))
        cand_trim = c.trim + delta
        # Clamp to source bounds including transition handle
        max_trim = src_frames - c.frames - handle
        cand_trim = max(0, min(max_trim, cand_trim))
        # Check same-source non-overlap against every other cut using the same file
        cand_end = cand_trim + c.frames + handle
        clash = any(
            ok != k and cand_trim < oe and os_ < cand_end
            for ok, os_, oe in occupied.get(key, ())
        )
        if clash or cand_trim == c.trim:
            new_cuts.append(c)
            report.append({"id": c.id, "shifted": 0, "skipped": "same_source_overlap" if clash else ""})
            continue
        # Update occupancy map for subsequent cuts
        occupied[key] = [(ok, cand_trim if ok == k else os_, cand_end if ok == k else oe) for ok, os_, oe in occupied[key]]
        new_cuts.append(c.model_copy(update={"trim": cand_trim}))
        report.append({"id": c.id, "shifted": cand_trim - c.trim, "anchor_frame": best_af, "peak_frame": peak_f})

    out_tl = tl.model_copy(update={"cuts": tuple(new_cuts)})
    return Timeline.model_validate(out_tl.model_dump(mode="json")), report
