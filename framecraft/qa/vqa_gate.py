"""Frame-by-frame technical gate: format, static runs, frozen backgrounds, black and duplicate frames, flashes, loudness, mono downmix, SSIM/PSNR.

  python -m framecraft.qa.vqa_gate VIDEO [--ref REFERENCE] [--timeline TIMELINE.json] [--json]

With a timeline, still pictures inside cuts marked "camera": "locked" (tripod, slides) are warnings. Everywhere else they fail the film.

A PASS covers measurable defects only. It does not replace watching the film at 100% size.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field

from framecraft.backends.base import Strict
from framecraft.media import decode, probe, run, tool

from . import flash_gate

SMALL = (180, 320)  # short side, long side of the analysis size


class Thresholds(Strict):
    """Starting points, not calibrated against human ratings. Tune them on your own footage."""
    width: int = 1080
    height: int = 1920
    fps: int = 24
    total_frames: int | None = None
    max_static_s: float = Field(default=1.0, gt=0)
    static_mad: float = 0.6       # mean gray difference to the first frame of the run
    max_frozen_bg_s: float = Field(default=1.0, ge=0)  # 0 turns the check off
    frozen_bg_mad: float = 0.8
    pulse_frames: int = Field(default=4, ge=0)
    black_mean: float = 20
    black_p99: float = 40         # both must be dark, so low-key scenes are not flagged
    dup_mad: float = 0.02
    dup_ratio: float = 0.05       # a frame that moves less than 5% of its neighbours is a stuck frame
    max_duplicates: int = 0
    lufs: tuple[float, float] = (-16.0, -13.0)
    max_true_peak: float = -1.0
    max_mono_loss_lu: float = 4.5  # lost when a phone sums the channels; unrelated channels lose 3, cancelling ones far more
    min_ssim: float = 0.95
    min_psnr: float = 35.0


def static_runs(gray: np.ndarray, limit: int, mad: float) -> list[tuple[int, int]]:
    """Inclusive runs longer than `limit` frames. Comparing with the run's first frame ignores noise and catches slow drift as motion."""
    out, start = [], 0
    for i in range(1, len(gray) + 1):
        if i == len(gray) or np.abs(gray[i].astype(np.int16) - gray[start]).mean() > mad:
            if i - start > limit:
                out.append((start, i - 1))
            start = i
    return out


def locked_spans(timeline) -> list[tuple[int, int]]:
    """Inclusive frame ranges of the cuts of a Timeline whose camera is locked."""
    return [(c.first, c.last) for c in timeline.cuts if c.camera == "locked"] if timeline else []


def split_by_camera(runs: list[tuple[int, int]], locked: list[tuple[int, int]], limit: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(defects, warnings). A run is a defect when more than `limit` frames of it lie outside locked shots."""
    out: tuple[list, list] = ([], [])
    for a, b in runs:
        inside = sum(max(0, min(b, y) - max(a, x) + 1) for x, y in locked)
        out[b - a + 1 - inside <= limit].append((a, b))
    return out


def background_change(gray: np.ndarray, anchor: np.ndarray, tiles: np.ndarray, mad: float) -> float:
    """Share of background tiles that differ from the anchor frame."""
    d = cv2.resize(np.abs(gray.astype(np.int16) - anchor).astype(np.float32), tiles.shape[::-1], interpolation=cv2.INTER_AREA)
    return float((d[tiles] > mad).mean())


def background_tiles(frame: np.ndarray, grid: tuple[int, int] = (32, 18)) -> np.ndarray:
    """Tiles of the outer 11% of the short side that have texture. Flat tiles are left out: an empty wall looks the same frozen or live."""
    grid = grid if frame.shape[0] >= frame.shape[1] else grid[::-1]
    f = frame.astype(np.float32)
    mean, square = (cv2.resize(x, grid[::-1], interpolation=cv2.INTER_AREA) for x in (f, f * f))
    ring = np.ones(grid, bool)
    ring[2:-2, 2:-2] = False
    return ring & (square - mean * mean > 4)


def detect_frozen_background(gray: np.ndarray, limit: int, mad: float = 0.8, pulse_frames: int = 4, subject: float = 0.35) -> list[tuple[int, int]]:
    """Inclusive runs longer than `limit` frames in which the border of the picture is a still image, whatever the subject does.

    static_runs() misses this defect because a moving subject changes the frame mean. H.264 re-encodes a still background every few
    frames, so it jumps and then returns to the same picture. A jump of up to `pulse_frames` frames that returns to the run's first
    frame therefore stays inside the run; real motion does not return. subject: share of the border that
    may change because the subject or its light reaches it. Frames with too little border texture are not judged."""
    out, start, n = [], 0, len(gray)
    while start < n:
        tiles = background_tiles(gray[start])
        last, i = start, start + 1
        if tiles.sum() >= 26:
            while i < n and i - last <= pulse_frames + 1:
                if background_change(gray[i], gray[start], tiles, mad) <= subject:
                    last = i
                i += 1
        if last - start + 1 > limit:
            out.append((start, last))
        start = last + 1
    return out


def black_frames(gray: np.ndarray, mean: float, p99: float) -> list[int]:
    return [i for i, f in enumerate(gray) if f.mean() < mean and np.percentile(f, 99) < p99]


def duplicate_frames(gray: np.ndarray, mad: float, ratio: float) -> list[int]:
    if len(gray) < 2:
        return []
    d = np.array([np.abs(b.astype(np.int16) - a).mean() for a, b in zip(gray, gray[1:])])
    near = np.minimum(np.r_[d[1:], d[-1:]], np.r_[d[:1], d[:-1]])
    return [int(i) + 1 for i in np.flatnonzero((d < mad) | (d < ratio * near))]


def loudness(video, *, mono: bool = False) -> dict[str, float]:
    """EBU R128 integrated loudness and true peak. mono=True measures the average of all channels."""
    n = probe(video)["channels"]
    pan = f"pan=mono|c0={'+'.join(f'{1 / n:.6f}*c{i}' for i in range(n))}," if mono else ""
    log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:a:0", "-af", f"{pan}ebur128=peak=true:framelog=quiet",
               "-f", "null", "-"]).stderr.decode("utf-8", "replace")
    s = log[log.rfind("Summary:"):]
    return {"lufs": float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", s)[1]), "true_peak": float(re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", s)[1])}


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of two uint8 gray images: Gaussian window, sigma 1.5, as in Wang et al. 2004."""
    x, y = a.astype(np.float64), b.astype(np.float64)
    g = lambda im: cv2.GaussianBlur(im, (11, 11), 1.5)  # noqa: E731
    mx, my = g(x), g(y)
    vx, vy, cov = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s[5:-5, 5:-5].mean())


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return 100.0 if mse == 0 else float(min(100.0, 10 * np.log10(255**2 / mse)))


def compare(reference, video, t: Thresholds) -> dict:
    """Full-size luma comparison. Different size or length is an error, never a misaligned score."""
    a, b = probe(reference), probe(video)
    if any(a[k] != b[k] for k in ("width", "height", "fps", "frames")):
        raise ValueError(f"reference and video differ in format: {a} / {b}")
    pairs = zip(decode(reference, a["width"], a["height"], gray=True), decode(video, a["width"], a["height"], gray=True), strict=True)
    scores = [(ssim(x, y), psnr(x, y)) for x, y in pairs]
    bad = [i for i, (s, p) in enumerate(scores) if s < t.min_ssim or p < t.min_psnr]
    return {"ssim_min": min(s for s, _ in scores), "psnr_min": min(p for _, p in scores), "bad_frames": bad}


def run_gate(video, t: Thresholds | None = None, reference=None, timeline=None) -> dict:
    """timeline: the Timeline of the film, to tell locked shots from frozen pictures."""
    t, info = t or Thresholds(), probe(video)
    size = SMALL if info["width"] <= info["height"] else SMALL[::-1]
    gray = np.stack(list(decode(video, *size, gray=True)))
    if timeline and timeline.total_frames != info["frames"]:
        raise ValueError("the timeline does not describe this video")
    locked, still, frozen = locked_spans(timeline), round(t.max_static_s * t.fps), round(t.max_frozen_bg_s * t.fps)
    static, held = split_by_camera(static_runs(gray, still, t.static_mad), locked, still)
    background, held_background = split_by_camera(detect_frozen_background(gray, frozen, t.frozen_bg_mad, t.pulse_frames) if frozen else [], locked, frozen)
    repeated = duplicate_frames(gray, t.dup_mad, t.dup_ratio)
    duplicates = [i for i in repeated if not any(a <= i <= b for a, b in locked)]  # a slide repeats its own picture
    r = {"video": Path(video).name, **info, "static": static, "frozen_background": background, "black": black_frames(gray, t.black_mean, t.black_p99), "duplicates": duplicates,
         "flash": flash_gate.run_gate(video, info)}
    warnings = [f"{what} in a locked shot: {x}" for what, x in ((f"static longer than {t.max_static_s:g} s", held),
                                                              (f"background still longer than {t.max_frozen_bg_s:g} s", held_background),
                                                              ("repeated frames", sorted(set(repeated) - set(duplicates))[:10])) if x]
    fails = [msg for bad, msg in (
        ((info["width"], info["height"]) != (t.width, t.height), f"size {info['width']}x{info['height']}, expected {t.width}x{t.height}"),
        (info["fps"] != f"{t.fps}/1" or not info["cfr"], f"frame rate {info['fps']} is not a constant {t.fps}"),
        (t.total_frames is not None and info["frames"] != t.total_frames, f"{info['frames']} frames, expected {t.total_frames}"),
        (r["static"], f"static longer than {t.max_static_s:g} s: {r['static']}"),
        (r["frozen_background"], f"background frozen longer than {t.max_frozen_bg_s:g} s: {r['frozen_background']}"),
        (r["black"], f"black frames {r['black'][:10]}"),
        (len(r["duplicates"]) > t.max_duplicates, f"duplicate frames {r['duplicates'][:10]}"),
        (not info["channels"], "no audio stream")) if bad] + r["flash"]["fails"]
    if info["channels"]:
        r["loudness"], r["mono"] = full, mono = loudness(video), loudness(video, mono=True)
        lo, hi = t.lufs
        if not lo <= full["lufs"] <= hi:
            fails.append(f"loudness {full['lufs']} LUFS, expected {lo} to {hi}")
        for name, x in (("true peak", full), ("mono peak", mono)):
            if x["true_peak"] > t.max_true_peak:
                fails.append(f"{name} {x['true_peak']} dBTP, maximum {t.max_true_peak}")
        # An R128 sum of two equal channels reads 3 LU above their average, so that much is expected and not a loss.
        expected = 10 * np.log10(info["channels"])
        r["mono_loss_lu"] = round(full["lufs"] - mono["lufs"] - expected, 2) if np.isfinite(full["lufs"]) else 0.0
        if r["mono_loss_lu"] > t.max_mono_loss_lu:
            fails.append(f"mono downmix loses {r['mono_loss_lu']} LU: channels cancel")
    if reference:
        r["reference"] = compare(reference, video, t)
        if r["reference"]["bad_frames"]:
            fails.append(f"{len(r['reference']['bad_frames'])} frames below SSIM {t.min_ssim} or PSNR {t.min_psnr}")
    return r | {"fails": fails, "warnings": warnings, "verdict": "FAIL" if fails else "PASS"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--ref", type=Path)
    ap.add_argument("--size", default="1080x1920", help="WIDTHxHEIGHT")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--max-frozen-bg", type=float, default=1.0, metavar="SECONDS", help="0 turns the check off")
    ap.add_argument("--timeline", type=Path, help='cuts with "camera": "locked" only warn about still pictures')
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    w, h = map(int, a.size.split("x"))
    timeline = None
    if a.timeline:
        from framecraft.post.master_assembler import Timeline
        timeline = Timeline.model_validate_json(a.timeline.read_bytes())
    r = run_gate(a.video, Thresholds(width=w, height=h, fps=a.fps, max_frozen_bg_s=a.max_frozen_bg), a.ref, timeline)
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else
          "\n".join([f"{r['verdict']} {r['video']} {r['frames']} frames", *r["fails"], *(f"warning: {x}" for x in r["warnings"])]))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
