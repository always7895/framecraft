"""Frame-by-frame technical gate: format, static runs, frozen backgrounds, black and duplicate frames, flashes, loudness, mono downmix, comparison.

  python -m framecraft.qa.vqa_gate VIDEO [--ref REFERENCE] [--timeline TIMELINE.json] [--json]

--ref is for the same film in another file: before and after an encode, or an old and a new render. It compares every
frame (SSIM, PSNR, spots, brightness, flicker) and the level, delay, length and content of the sound. The limits for brightness, flicker and sound are
uncalibrated starting points. A reference without sound is a warning, because then the sound was not compared.

With a timeline, still pictures inside cuts marked "camera": "locked" (tripod, slides) are warnings. Everywhere else they fail the film.

A PASS covers measurable defects only. It does not replace watching the film at 100% size.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field

from framecraft.backends.base import Strict
from framecraft.media import _times, decode, probe, run, tool

from . import flash_gate

SMALL = (180, 320)  # short side, long side of the analysis size
RATE = 48000  # of the sound comparison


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
    # against a reference
    max_tile_shift: float = 12.0         # mean gray of a tile of 16x16; a small spot hardly moves SSIM and PSNR of a whole frame
    max_luma_shift: float = 1.5          # mean gray of a frame, 0 to 255
    max_flicker: float = 1.0             # change of that difference from one frame to the next
    max_gain_db: float = 0.1
    max_delay_ms: float = 10.0           # sound against picture
    max_audio_length_diff_s: float = 0.05
    max_window_error_db: float = -10.0   # what is left of half a second when level and delay are taken out; 0: a different sound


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
    d = cv2.resize(cv2.absdiff(gray, anchor).astype(np.float32), tiles.shape[::-1], interpolation=cv2.INTER_AREA)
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


def _p99_lt(frame: np.ndarray, limit: float) -> bool:
    """Bit-exact check for np.percentile(frame, 99) < limit in O(N) using 256-bin histogram for uint8."""
    n = frame.size
    if n == 0:
        return True
    idx_f = 0.99 * (n - 1)
    lo = int(idx_f)
    hi = min(lo + 1, n - 1)
    if frame.dtype == np.uint8:
        counts = np.bincount(frame.ravel(), minlength=256)
        cs = np.cumsum(counts)
        v_lo = int(np.searchsorted(cs, lo + 1))
        v_hi = int(np.searchsorted(cs, hi + 1))
        return v_lo + (v_hi - v_lo) * (idx_f - lo) < limit
    part = np.partition(frame.ravel(), (lo, hi))
    return float(part[lo]) + (float(part[hi]) - float(part[lo])) * (idx_f - lo) < limit


def black_frames(gray: np.ndarray, mean: float, p99: float) -> list[int]:
    if len(gray) == 0:
        return []
    if isinstance(gray, np.ndarray) and gray.ndim == 3:
        cand = np.flatnonzero(gray.mean(axis=(1, 2)) < mean)
        return [int(i) for i in cand if _p99_lt(gray[int(i)], p99)]
    return [i for i, f in enumerate(gray) if f.mean() < mean and _p99_lt(f, p99)]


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


# shortcut: the whole sound of both films is in memory, about 1.5 GB per hour of stereo; compare in pieces when films get that long
def _sound(video, channels: int, copyts: bool) -> np.ndarray:
    """Samples by channels, with silence where the stream starts after time 0."""
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", *(["-copyts"] if copyts else []), "-i", str(video), "-map", "0:a:0", "-af", f"aresample={RATE}:async=1:first_pts=0",
               "-ac", str(channels), "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, channels)


def sound_delay(a: np.ndarray, b: np.ndarray, reach: int) -> int:
    """By how many samples b is late, at most `reach`. Each lag is judged by its own overlap, so a steady tone that starts late is found as well."""
    n = min(len(a), len(b))
    if n < 2:
        return 0
    reach = min(reach, n // 2)
    a, b, size = a[:n].astype(np.float64), b[:n].astype(np.float64), 1 << (n + reach).bit_length()
    product = sum(np.fft.irfft(np.conj(np.fft.rfft(a[:, c], size)) * np.fft.rfft(b[:, c], size), size) for c in range(a.shape[1]))
    lags = np.arange(-reach, reach + 1)
    ea, eb = (np.r_[0, np.cumsum((x ** 2).sum(1))] for x in (a, b))
    late, early = np.maximum(lags, 0), np.maximum(-lags, 0)
    energy = (ea[n - late] - ea[early]) * (eb[n - early] - eb[late])
    if energy.max() <= 1e-12:  # one of them is silent
        return 0
    score = product[lags] / np.sqrt(np.maximum(energy, energy.max() * 1e-6))
    if score[reach] > score.max() - 1e-3:
        return 0
    return int(min(lags[score > score.max() - 1e-5], key=abs))  # a steady tone also fits itself one wave later


def tile_shift(a: np.ndarray, b: np.ndarray) -> float:
    d = b.astype(np.float32) - a
    return float(np.abs(cv2.resize(d, (max(1, d.shape[1] // 16), max(1, d.shape[0] // 16)), interpolation=cv2.INTER_AREA)).max())


def compare_sound(reference, video, channels: int) -> dict:
    at = [_times(str(p), (st := Path(p).stat()).st_size, st.st_mtime_ns) for p in (reference, video)]
    known = all(at)
    a, b = (_sound(p, channels, known) for p in (reference, video))
    late = sound_delay(a, b, 2 * RATE)
    picture = at[1][0] - at[0][0] if known else 0.0
    x, y = a[max(0, -late):].astype(np.float64), b[max(0, late):].astype(np.float64)
    n, tiny = min(len(x), len(y)), 1e-12
    x, y = x[:n], y[:n]
    power = [float((v ** 2).mean()) + tiny if n else tiny for v in (x, y)]
    gain = 10 * np.log10(power[1] / power[0])
    worst = {"at_s": 0.0, "error_db": -120.0}
    for i in range(0, n, RATE // 2):
        u, v = x[i:i + RATE // 2] * 10 ** (gain / 20), y[i:i + RATE // 2]
        loud = max((u ** 2).mean(), (v ** 2).mean())
        if loud > 1e-5 and (e := 10 * np.log10(((v - u) ** 2).mean() / loud + tiny)) > worst["error_db"]:  # below -50 dBFS nobody hears the difference
            worst = {"at_s": round(i / RATE, 2), "error_db": round(float(e), 1)}
    return {"length_diff_s": round((len(b) - len(a)) / RATE, 4), "gain_db": round(float(gain), 3), "delay_ms": round(1000 * (late / RATE - picture), 2), "worst_window": worst}


def compare(reference, video, t: Thresholds) -> dict:
    """Full-size luma comparison, and the sound. Different size or length is an error, never a misaligned score."""
    a, b = probe(reference), probe(video)
    if any(a[k] != b[k] for k in ("width", "height", "fps", "frames")):
        raise ValueError(f"reference and video differ in format: {a} / {b}")
    pairs = zip(decode(reference, a["width"], a["height"], gray=True), decode(video, a["width"], a["height"], gray=True), strict=True)
    scores = [(ssim(x, y), psnr(x, y), tile_shift(x, y), float(y.mean() - x.mean())) for x, y in pairs]
    bad = [i for i, (s, p, d, _) in enumerate(scores) if s < t.min_ssim or p < t.min_psnr or d > t.max_tile_shift]
    shift = np.array([x for *_, x in scores])
    flicker = np.abs(np.diff(shift, prepend=shift[:1]))
    r = {"ssim_min": min(s for s, *_ in scores), "psnr_min": min(p for _, p, *_ in scores), "tile_shift_max": round(max(d for *_, d, _ in scores), 3), "bad_frames": bad,
         "luma_shift_max": round(float(np.abs(shift).max()), 3), "flicker_max": round(float(flicker.max()), 3), "audio": "not_compared"}
    fails = [msg for wrong, msg in (
        (bad, f"{len(bad)} frames differ (SSIM below {t.min_ssim}, PSNR below {t.min_psnr} or a spot), the first is {bad[:1]}"),
        (r["luma_shift_max"] > t.max_luma_shift, f"brightness is off by {r['luma_shift_max']} at frame {np.abs(shift).argmax()}, maximum {t.max_luma_shift}"),
        (r["flicker_max"] > t.max_flicker, f"brightness jumps by {r['flicker_max']} at frame {flicker.argmax()}, maximum {t.max_flicker}")) if wrong]
    warnings = []
    if not a["channels"]:
        warnings.append("the reference has no sound, so the sound was not compared")
    elif a["channels"] != b["channels"]:
        fails.append(f"the sound has {b['channels']} channels, the reference {a['channels']}")
    else:
        r["audio"] = s = compare_sound(reference, video, a["channels"])
        fails += [msg for wrong, msg in (
            (abs(s["length_diff_s"]) > t.max_audio_length_diff_s, f"the length of the sound differs by {s['length_diff_s']} s, maximum {t.max_audio_length_diff_s}"),
            (abs(s["gain_db"]) > t.max_gain_db, f"the sound differs by {s['gain_db']} dB in level, maximum {t.max_gain_db}"),
            (abs(s["delay_ms"]) > t.max_delay_ms, f"the sound is {s['delay_ms']} ms late against the picture, maximum {t.max_delay_ms}"),
            (s["worst_window"]["error_db"] > t.max_window_error_db, f"a different sound at {s['worst_window']['at_s']} s")) if wrong]
    return r | {"fails": [f"reference: {x}" for x in fails], "warnings": [f"reference: {x}" for x in warnings]}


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
        if np.isfinite(full["lufs"]) and np.isfinite(mono["lufs"]):
            r["mono_loss_lu"] = round(full["lufs"] - mono["lufs"] - expected, 2)
        elif np.isfinite(full["lufs"]):
            r["mono_loss_lu"] = 99.0  # total phase cancellation (-inf mono) kept JSON-finite
        else:
            r["mono_loss_lu"] = 0.0
        if r["mono_loss_lu"] > t.max_mono_loss_lu:
            fails.append(f"mono downmix loses {r['mono_loss_lu']} LU: channels cancel")
    if reference:
        r["reference"] = compare(reference, video, t)
        fails += r["reference"]["fails"]
        warnings += r["reference"]["warnings"]
    return r | {"fails": fails, "warnings": warnings, "verdict": "FAIL" if fails else "PASS"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--ref", type=Path, help="the same film in another file: picture, brightness, flicker and sound have to match")
    ap.add_argument("--size", default="1080x1920", help="WIDTHxHEIGHT")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--max-frozen-bg", type=float, default=1.0, metavar="SECONDS", help="0 turns the check off")
    ap.add_argument("--timeline", type=Path, help='cuts with "camera": "locked" only warn about still pictures')
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        w, h = map(int, a.size.split("x"))
        timeline = None
        if a.timeline:
            from framecraft.post.master_assembler import Timeline
            timeline = Timeline.model_validate_json(a.timeline.read_bytes())
        r = run_gate(a.video, Thresholds(width=w, height=h, fps=a.fps, max_frozen_bg_s=a.max_frozen_bg), a.ref, timeline)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        print("error:", *str(e).split(), file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else
          "\n".join([f"{r['verdict']} {r['video']} {r['frames']} frames", *r["fails"], *(f"warning: {x}" for x in r["warnings"])]))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
