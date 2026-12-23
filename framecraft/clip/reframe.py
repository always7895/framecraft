"""Turn a wide film into 9:16 and keep the speaker in the picture.

  framecraft reframe FILM.mp4 --out VERTICAL.mp4 [--size 1080x1920] [--report FILE.json]

One face is followed, the largest one near the last position. Without a face the crop goes to what moves, then to where the detail is. The path has a
dead zone and an exponential moving average, so small movements of the head do not move the picture; at a shot change it jumps instead of panning.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

from framecraft.media import Encoder, atomic_write_json, decode, probe, run, tool

from .clipper import shot_changes
from .faces import Box, haar

LOOK_HZ = 6        # how often a frame is searched
HOLD_S = 1.0       # a face that is lost for a moment is waited for
TAU_S = 0.45       # time constant of the moving average
DEAD = 0.06        # dead zone to each side, as a share of the crop


def smooth(targets: np.ndarray, fps: float, dead: float, cuts: tuple[int, ...] = (), tau_s: float = TAU_S) -> np.ndarray:
    """One position per frame. The target first has to leave the dead zone, then the camera follows with an exponential moving average.
    cuts: frames where the camera starts anew at the middle of the next half second."""
    alpha, out = 1 - math.exp(-1 / (fps * tau_s)), np.empty(len(targets))
    starts = {0, *cuts}
    for i, t in enumerate(targets):
        if i in starts:
            stop = min([len(targets), i + max(1, round(fps / 2)), *(c for c in cuts if c > i)])
            aim = pos = float(np.median(targets[i:stop]))
        if abs(t - aim) > dead:
            aim = t - math.copysign(dead, t - aim)
        pos += alpha * (aim - pos)
        out[i] = pos
    return out


def _centre(weight: np.ndarray) -> float:
    """Centre of gravity along the axis, 0..1."""
    return float((weight * (np.arange(len(weight)) + 0.5)).sum() / weight.sum() / len(weight))


def _moving(gray: np.ndarray, before: np.ndarray, axis: int) -> float | None:
    d = cv2.absdiff(gray, before).astype(np.float32)
    d[d < 12] = 0  # noise and compression
    return _centre(d.sum(axis=axis)) if (d > 0).mean() > 0.002 else None


def _detail(gray: np.ndarray, axis: int) -> float | None:
    d = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.CV_32F)).sum(axis=axis)
    return _centre(d) if d.sum() / gray.size > 0.5 else None


def follow(video, info: dict, fps: float, axis: int, cuts: list[int], faces: Callable[[np.ndarray], list[Box]] | None) -> tuple[np.ndarray, dict[str, int]]:
    """Where to look, 0..1 along the free axis, for every frame; and how many looks used a face, motion, detail, or the last position."""
    scale = min(1.0, 640 / max(info["width"], info["height"]))
    w, h = round(info["width"] * scale), round(info["height"] * scale)
    every, starts = max(1, round(fps / LOOK_HZ)), set(cuts)
    at: list[int] = []
    spots: list[float] = []
    used = {"face": 0, "motion": 0, "detail": 0, "hold": 0}
    last, seen, before = 0.5, -math.inf, None
    for i, gray in enumerate(decode(video, w, h, gray=True)):
        if i in starts:
            seen, before = -math.inf, None  # another picture: the old face and the old frame mean nothing here
        elif i % every:
            continue
        spot, how = None, "hold"
        boxes = faces(gray) if faces else []
        if boxes:
            size = w if axis == 0 else h
            near = seen > -math.inf
            x = max(boxes, key=lambda b: b[2] * b[3] * (math.exp(-6 * abs((b[axis] + b[axis + 2] / 2) / size - last)) if near else 1))
            spot, how, seen = (x[axis] + x[axis + 2] / 2) / size, "face", i
        elif i - seen > HOLD_S * fps:
            if before is not None and (spot := _moving(gray, before, axis)) is not None:
                how = "motion"
            elif i in starts or i == 0:  # a still picture keeps the place it has
                spot = _detail(gray, axis)
                how = "detail" if spot is not None else "hold"
                last = 0.5 if spot is None else last
        last = last if spot is None else spot
        used[how] += 1
        at.append(i)
        spots.append(last)
        before = gray
    # a step per look, not a slope: a slope would start to move before the thing it follows
    return np.array(spots)[np.searchsorted(at, np.arange(info["frames"]), "right") - 1], used


def _steady(video: Path, info: dict, folder: Path) -> tuple[Path, dict]:
    """The film itself, or a copy with a constant frame rate and upright pixels, as phones often record neither."""
    log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"]).stderr.decode("utf-8", "replace")
    turned = re.search(r"rotation of (-?[\d.]+)", log.split("Output #0")[0])
    if info["cfr"] and not (turned and float(turned[1])):
        return video, info
    num, den = map(int, info["fps"].split("/"))
    fps = info["fps"] if info["cfr"] else min(60, max(1, round(num / den)))
    copy = folder / "steady.mp4"
    run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf", f"fps={fps}:start_time=0", "-an", "-c:v", "libx264", "-crf", "10",
         "-preset", "fast", "-pix_fmt", "yuv420p", str(copy)], out=copy)
    return copy, probe(copy)


def reframe(video, out, *, width: int = 1080, height: int = 1920, faces: Callable[[np.ndarray], list[Box]] | None = None, dead: float = DEAD, tau_s: float = TAU_S) -> dict:
    """Write the vertical film. faces: your own detector; the default is haar()."""
    video, out = Path(video), Path(out)
    if width * 16 != height * 9 or width % 2 or height % 2:
        raise ValueError(f"{width}x{height} is not 9:16 with even sides; use 1080x1920, 720x1280 or 540x960")
    if out.resolve() == video.resolve():
        raise ValueError("the output would replace the film")
    if not 0 <= dead < 0.5 or tau_s <= 0:
        raise ValueError("dead has to be from 0 to below 0.5, and tau_s above 0")
    faces = faces or haar()
    sound = probe(video)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        source, info = _steady(video, sound, Path(t))
        w, h, fps = info["width"], info["height"], Fraction(info["fps"])
        cw, ch = (round(h * 9 / 16), h) if w * 16 >= h * 9 else (w, round(w * 16 / 9))
        axis = 0 if cw < w else 1
        size, crop = (w, cw) if axis == 0 else (h, ch)
        cuts = shot_changes(source, info)
        looks, used = follow(source, info, float(fps), axis, cuts, faces)
        raw = np.clip(looks * size, crop / 2, size - crop / 2)
        path = np.clip(smooth(raw, float(fps), dead * crop, tuple(cuts), tau_s), crop / 2, size - crop / 2)
        silent = Path(t) / "picture.mp4"
        shrink = cv2.INTER_AREA if cw > width else cv2.INTER_LANCZOS4
        with Encoder(silent, width, height, fps) as enc:
            for f, c in zip(decode(source, w, h), path, strict=True):
                middle = (c - 0.5, h / 2 - 0.5) if axis == 0 else (w / 2 - 0.5, c - 0.5)
                enc.write(cv2.resize(cv2.getRectSubPix(f, (cw, ch), middle), (width, height), interpolation=shrink).tobytes())
        try:
            # the sound of the original, untouched when MP4 can hold it as it is
            codec = ["-c:a", "copy"] if sound["audio_codec"] == "aac" else ["-c:a", "aac", "-b:a", "192k"]
            run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(silent), "-i", str(video), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", *codec,
                 "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", str(out)], out=out)
            got = probe(out)
            if (got["width"], got["height"], got["frames"], bool(got["channels"])) != (width, height, info["frames"], bool(sound["channels"])):
                raise RuntimeError(f"the result has {got['width']}x{got['height']}, {got['frames']} frames, {got['channels']} channels")
        except RuntimeError:
            out.unlink(missing_ok=True)
            raise
    step = np.abs(np.diff(path)) / crop if len(path) > 1 else np.zeros(1)
    step[[c - 1 for c in cuts]] = 0  # jumps on purpose
    r = {"video": out.name, "width": width, "height": height, "fps": got["fps"], "frames": got["frames"], "audio": got["audio_codec"], "crop": [cw, ch], "shot_changes": cuts,
         "looks": used, "face_detector": "found" if faces else "missing: this OpenCV has no Haar cascade; install opencv-python-headless below version 5",
         "largest_step": round(float(step.max()), 5), "travel": {"wanted": round(float(np.abs(np.diff(raw)).sum() / crop), 3), "smoothed": round(float(step.sum()), 3)},
         "path": [round(float(x), 2) for x in path]}
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft reframe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", default="1080x1920", help="9:16")
    ap.add_argument("--dead-zone", type=float, default=DEAD, help="how far the subject may move before the picture does, as a share of its width")
    ap.add_argument("--report", type=Path, help="write everything, with the position in every frame, to this JSON file")
    a = ap.parse_args(argv)
    try:
        width, height = map(int, a.size.lower().split("x"))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        r = reframe(a.video, a.out, width=width, height=height, dead=a.dead_zone)
        if a.report:
            atomic_write_json(a.report, r)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in r.items() if k != "path"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
