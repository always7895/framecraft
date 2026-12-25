"""Platform UI safe-zone occlusion gate for 9:16 vertical short-form video (Shorts, TikTok, Reels, Xiaohongshu, Douyin).

  framecraft safezone --timeline TIMELINE.json [--platforms all|youtube_shorts,tiktok,instagram_reels,xiaohongshu,douyin]

Checks whether text cards, captions, or declared hero bounding boxes collide with platform UI buttons (right-side action stack,
bottom description/progress bar, top header/status bar). Approximate starting points; always preview in-app before publishing.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from framecraft.post.master_assembler import Timeline

# Normalized (0..1) safe margins (top, bottom, left, right) keeping clear of platform UI chrome on 9:16 screens
PLATFORM_SAFE_ZONES: dict[str, dict[str, float]] = {
    "youtube_shorts":  {"top": 0.10, "bottom": 0.20, "left": 0.05, "right": 0.16},
    "tiktok":          {"top": 0.12, "bottom": 0.24, "left": 0.05, "right": 0.18},
    "instagram_reels": {"top": 0.12, "bottom": 0.22, "left": 0.05, "right": 0.16},
    "xiaohongshu":     {"top": 0.11, "bottom": 0.20, "left": 0.05, "right": 0.15},
    "douyin":          {"top": 0.12, "bottom": 0.24, "left": 0.05, "right": 0.18},
}


def check_box(box: tuple[float, float, float, float], platforms: Sequence[str] = ()) -> dict[str, Any]:
    """Check a normalized (x0, y0, x1, y1) box in [0, 1] against selected platform UI exclusion zones."""
    x0, y0, x1, y1 = box
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f"invalid normalized box {box}; require 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1")
    targets = list(PLATFORM_SAFE_ZONES) if not platforms or "all" in platforms else list(platforms)
    if bad := [p for p in targets if p not in PLATFORM_SAFE_ZONES]:
        raise ValueError(f"unknown platform(s): {bad}; choose {', '.join(PLATFORM_SAFE_ZONES)}")

    per_platform: dict[str, dict[str, Any]] = {}
    fails: list[str] = []
    for p in targets:
        z = PLATFORM_SAFE_ZONES[p]
        hits = []
        if y0 < z["top"]:
            hits.append(f"top UI zone (y0={y0:.2f} < {z['top']:.2f})")
        if y1 > 1.0 - z["bottom"]:
            hits.append(f"bottom caption/bar zone (y1={y1:.2f} > {1.0 - z['bottom']:.2f})")
        if x0 < z["left"]:
            hits.append(f"left margin (x0={x0:.2f} < {z['left']:.2f})")
        if x1 > 1.0 - z["right"]:
            hits.append(f"right action buttons (x1={x1:.2f} > {1.0 - z['right']:.2f})")
        per_platform[p] = {"ok": not hits, "collisions": hits}
        if hits:
            fails.append(f"{p}: {'; '.join(hits)}")
    return {"box": [round(v, 3) for v in box], "platforms": per_platform, "fails": fails, "verdict": "FAIL" if fails else "PASS"}


def check_timeline(tl: Timeline, platforms: Sequence[str] = ()) -> dict[str, Any]:
    """Check a Timeline's safe_area and card vertical placements against platform UI zones."""
    sa = tl.safe_area
    area_box = (sa.left, sa.top, 1.0 - sa.right, 1.0 - sa.bottom)
    area_res = check_box(area_box, platforms)
    warnings: list[str] = []
    if tl.width >= tl.height:
        warnings.append("NON_VERTICAL_FRAME: platform safe-zone presets are calibrated for 9:16 vertical video")
    for idx, c in enumerate(tl.cards, 1):
        if c.position == "bottom" and sa.bottom < 0.20:
            warnings.append(f"card[{idx}] at bottom with safe_area.bottom={sa.bottom:.2f} may touch TikTok/Douyin bottom chrome")
    return {
        "safe_area_box": area_res["box"],
        "platforms": area_res["platforms"],
        "fails": area_res["fails"],
        "warnings": warnings,
        "verdict": area_res["verdict"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft safezone", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--timeline", type=Path, help="Timeline JSON to inspect")
    ap.add_argument("--box", help="normalized x0,y0,x1,y1 box (e.g. 0.08,0.14,0.80,0.74)")
    ap.add_argument("--platforms", default="all", help="comma-separated platforms or 'all'")
    a = ap.parse_args(argv)
    try:
        plats = [p.strip() for p in a.platforms.split(",") if p.strip()]
        if a.timeline:
            tl = Timeline.model_validate_json(a.timeline.read_bytes())
            res = check_timeline(tl, plats)
        elif a.box:
            vals = tuple(float(v) for v in a.box.split(","))
            if len(vals) != 4:
                raise ValueError("--box needs 4 comma-separated floats: x0,y0,x1,y1")
            res = check_box(vals, plats)  # type: ignore[arg-type]
        else:
            ap.error("provide --timeline TIMELINE.json or --box x0,y0,x1,y1")
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 1 if res["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
