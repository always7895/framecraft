"""Suggest covers: the best still frames of a film, for a person to choose from.

  reelforge covers FILM.mp4 --out DIR [--count 5] [--title "HOW LIGHT BENDS"] [--faces]

Black, blank and blurred frames are left out, and no two suggestions look alike. The rest is ranked by sharpness, exposure and contrast, with --faces also
by a visible face. Writes cover_1.png ... at the size of the film and covers_report.json. Put at_s of your choice into cover_s of meta.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from reelforge.clip.faces import detector as face_detector
from reelforge.media import atomic_write_json, decode, probe, write_image
from reelforge.qa.structure_gate import FORECAST, similarity
from reelforge.qa.vqa_gate import Thresholds, black_frames

from .master_assembler import Card, CardLayer, Cut, Timeline

SAMPLES = 240
WEIGHTS = {"sharpness": 0.45, "exposure": 0.3, "contrast": 0.25}  # taste, not fitted to click rates
FACE = 0.5             # what a face adds with --faces
BLUR = 0.35            # of the median sharpness of the film
ALIKE = 0.9            # correlation of two pictures


def measure(gray: np.ndarray) -> dict[str, float]:
    """Laplacian variance, share of the exposure range that is used well, and spread of the grays."""
    lost = float(((gray < 6) | (gray > 249)).mean())
    return {"laplacian": float(cv2.Laplacian(gray, cv2.CV_64F).var()), "exposure": max(0.0, 1 - abs(float(gray.mean()) - 118) / 118) * (1 - lost),
            "contrast": min(1.0, float(gray.std()) / 64)}


def pick(video, info: dict, count: int = 5, faces: bool = False) -> tuple[list[dict], dict]:
    """The chosen frames, best first, and how many were left out and why."""
    if count < 1:
        raise ValueError("count has to be at least 1")
    find = face_detector() if faces else None
    if faces and not find:
        raise ValueError("no face detector available (bundled YuNet ONNX and OpenCV Haar both unavailable); leave --faces out")
    num, den = map(int, info["fps"].split("/"))
    scale = min(1.0, 640 / max(info["width"], info["height"]))
    w, h = round(info["width"] * scale), round(info["height"] * scale)
    every, t = max(1, info["frames"] // SAMPLES), Thresholds()
    rows, left = [], {"black": 0, "blank": 0, "blurred": 0}
    for k, gray in enumerate(decode(video, w, h, gray=True, every=every)):
        i = k * every
        if black_frames(gray[None], t.black_mean, t.black_p99):
            left["black"] += 1
        elif gray.std() < 6:
            left["blank"] += 1
        else:
            face = max((b[2] * b[3] for b in find(gray)), default=0) / gray.size if find else 0.0
            rows.append({"frame": i, "at_s": round(i * den / num, 3), **measure(gray), "face": face, "gray": cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)})
    if not rows:
        raise ValueError("every frame is black or blank")
    middle = float(np.median([r["laplacian"] for r in rows]))
    sharp = [r for r in rows if r["laplacian"] >= BLUR * middle]
    left["blurred"] = len(rows) - len(sharp)
    best = max(r["laplacian"] for r in sharp)
    for r in sharp:
        r["sharpness"] = float(np.sqrt(r["laplacian"] / best))
        r["score"] = sum(v * r[k] for k, v in WEIGHTS.items()) + FACE * min(1.0, r["face"] / 0.05)
    sharp.sort(key=lambda r: (-r["score"], r["frame"]))
    apart, chosen = info["frames"] / (3 * count), []
    for near, alike in ((apart, ALIKE), (0, ALIKE), (apart / 2, 0.98)):  # a film of one long shot has only similar frames to offer
        for r in sharp:
            if len(chosen) < count and r not in chosen and all(
                    abs(r["frame"] - c["frame"]) > near and similarity(c["gray"], r["gray"]) < alike and np.abs(r["gray"].astype(np.int16) - c["gray"]).mean() > 2 for c in chosen):
                chosen.append(r)
    return sorted(chosen, key=lambda r: -r["score"]), left


def titled(frame: np.ndarray, title: str, video: Path) -> np.ndarray:
    """The frame with a title in the safe area, on the weakest backing that keeps it readable. The same code draws the cards of a film."""
    h, w = frame.shape[:2]
    tl = Timeline(width=w, height=h, total_frames=1, cuts=[Cut(id="cover", first=0, last=0, source=video)])
    layer = CardLayer(Card(text=title, first=0, last=0, position="bottom", size=0.09, backing="clean_shadow"), tl)
    layer.solve([frame])
    out = frame.copy()
    layer.draw(out)
    return out


def covers(video, out, *, count: int = 5, title: str = "", faces: bool = False) -> dict:
    video, out = Path(video), Path(out)
    info = probe(video)
    chosen, left = pick(video, info, count, faces)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for n, r in enumerate(chosen, 1):
        frame = next(iter(decode(video, info["width"], info["height"], start=r["frame"], count=1)))
        files = {"file": f"cover_{n}.png"}
        write_image(out / files["file"], frame)
        if title:
            files["titled"] = f"cover_{n}_title.png"
            write_image(out / files["titled"], titled(frame, title, video))
        rows.append({"rank": n, **files, "frame": r["frame"], "at_s": r["at_s"], "score": round(r["score"], 4),
                     **{k: round(r[k], 4) for k in ("laplacian", *WEIGHTS, *(["face"] if faces else []))}})
    notes = [] if len(rows) == count else [f"only {len(rows)} frames are sharp and different enough"]
    report = {"video": video.name, "covers": rows, "left_out": left, "notes": notes, "choice": "a person picks; put at_s into cover_s of meta.json", "forecast": FORECAST}
    atomic_write_json(out / "covers_report.json", report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge covers", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=5)
    ap.add_argument("--title", default="", help="also write every cover with this title on it")
    ap.add_argument("--faces", action="store_true", help="prefer frames that show a face")
    a = ap.parse_args(argv)
    try:
        r = covers(a.video, a.out, count=a.count, title=a.title, faces=a.faces)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
