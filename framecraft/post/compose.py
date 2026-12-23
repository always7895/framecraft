"""Two pictures in one, made before the edit: picture in picture, or a split screen. The result is an ordinary clip for a timeline or a brief.

  framecraft compose pip MAIN INSET --out CLIP.mp4 [--seconds 3 --size 1080x1920 --fps 24 --corner top-right --scale 0.36]
  framecraft compose split TOP BOTTOM --out CLIP.mp4 [--ratio 0.5]

MAIN, INSET, TOP and BOTTOM are films or pictures. A film has to last as long as the clip; it is never held or repeated. A picture gets a slow
push-in. That is computed motion over a still, so CLIP.mp4.compose.json says "motion_evidence": "synthetic", and provenance.json repeats it.
The clip has no sound. The rights of both inputs are yours to declare for the clip.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from framecraft.media import Encoder, atomic_write_json, conform, decode, read_image, sha256_file

PICTURES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
PUSH = 0.08  # how much closer a picture is at the end


def _still(path: Path, width: int, height: int, frames: int) -> Iterator[np.ndarray]:
    im = read_image(path)
    k = max(width / im.shape[1], height / im.shape[0])
    for i in range(frames):
        z = k * (1 + PUSH * i / max(1, frames - 1))
        move = np.float32([[z, 0, (width - z * im.shape[1]) / 2], [0, z, (height - z * im.shape[0]) / 2]])
        yield cv2.warpAffine(im, move, (width, height), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _layer(path: Path, width: int, height: int, fps: int, frames: int, folder: Path) -> Iterator[np.ndarray]:
    if path.suffix.lower() in PICTURES:
        return _still(path, width, height, frames)
    fit = folder / f"{width}x{height}-{len(list(folder.iterdir()))}.mp4"
    conform(path, fit, width, height, fps, frames, hold=False)
    return decode(fit, width, height)


def _even(x: float) -> int:
    return max(16, round(x / 2) * 2)


def compose(layout: str, first: Path, second: Path, out: Path, *, seconds: float = 3.0, width: int = 1080, height: int = 1920, fps: int = 24,
            corner: str = "top-right", scale: float = 0.36, ratio: float = 0.5) -> dict:
    if layout not in ("pip", "split") or corner not in CORNERS or not 0.15 <= scale <= 0.6 or not 0.2 <= ratio <= 0.8 or seconds <= 0:
        raise ValueError("layout is pip or split; scale lies between 0.15 and 0.6, ratio between 0.2 and 0.8, and seconds above 0")
    for p in (first, second):
        if not p.is_file():
            raise FileNotFoundError(f"missing {p.name}")
        if p.resolve() == out.resolve():
            raise ValueError("the clip would overwrite one of its inputs")
    frames = max(1, round(seconds * fps))
    if layout == "pip":  # the inset has the shape of the film and stands clear of the edge
        w, h, gap = _even(width * scale), _even(height * scale), round(min(width, height) * 0.06)
        sizes, x, y = [(width, height), (w, h)], gap if corner.endswith("left") else width - gap - w, gap if corner.startswith("top") else height - gap - h
    else:
        h = _even(height * ratio)
        sizes = [(width, h), (width, height - h)]
    with tempfile.TemporaryDirectory() as t:
        layers = [_layer(p, *size, fps, frames, Path(t)) for p, size in zip((first, second), sizes)]
        with Encoder(out, width, height, fps) as enc:
            for a, b in zip(*layers, strict=True):
                if layout == "split":
                    page = np.concatenate([a, b])
                else:
                    page, edge = a.copy(), max(1, min(width, height) // 270)
                    page[y - edge:y + b.shape[0] + edge, x - edge:x + b.shape[1] + edge] = 245
                    page[y:y + b.shape[0], x:x + b.shape[1]] = b
                enc.write(page.tobytes())
    stills = [p.name for p in (first, second) if p.suffix.lower() in PICTURES]
    r = {"clip": out.name, "sha256": sha256_file(out), "layout": layout, "frames": frames, "inputs": {p.name: sha256_file(p) for p in (first, second)},
         "stills": stills, "motion_evidence": "synthetic" if stills else ""}
    atomic_write_json(_note(out), r)
    return r


def _note(clip: Path) -> Path:
    return clip.with_name(clip.name + ".compose.json")


def evidence(clip: Path) -> str:
    """What compose() wrote about this very file. Empty for any other clip."""
    if not _note(clip).is_file():
        return ""
    r = json.loads(_note(clip).read_text(encoding="utf-8"))
    return str(r.get("motion_evidence", "")) if r.get("sha256") == sha256_file(clip) else ""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft compose", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("layout", choices=("pip", "split"))
    ap.add_argument("first", type=Path, help="MAIN or TOP")
    ap.add_argument("second", type=Path, help="INSET or BOTTOM")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--size", default="1080x1920", help="WIDTHxHEIGHT")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--corner", choices=CORNERS, default="top-right")
    ap.add_argument("--scale", type=float, default=0.36, help="pip: size of the inset")
    ap.add_argument("--ratio", type=float, default=0.5, help="split: height of the upper part")
    a = ap.parse_args(argv)
    try:
        width, height = map(int, a.size.lower().split("x"))
        r = compose(a.layout, a.first, a.second, a.out, seconds=a.seconds, width=width, height=height, fps=a.fps, corner=a.corner, scale=a.scale, ratio=a.ratio)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
