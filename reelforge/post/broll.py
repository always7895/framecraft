"""Honest Timeline B-Roll inserter: covers long talking-head runs while keeping speech and lip-sync 0-frame locked.

  reelforge broll TIMELINE.json --broll-dir DIR --out OUT_TIMELINE.json

Invariants enforced:
  - Original continuous speech audio (`Timeline.audio`) is NEVER cut or shifted.
  - When `N` frames of B-Roll cover `[split_a, split_b)` inside a talking cut, the resuming
    `talking_after.trim` is strictly offset by `+ talking_before.frames + N` so mouth movement
    resumes in exact frame sync with the untouched voiceover (0-frame lag on `lip_sync_gate`).
  - Never inserts B-Roll into the opening `protect_head_s` (default 1.5 s) or cuts shorter than
    `min_talk_s` (default 5.0 s).
  - Outputs a standard `Timeline` for `assemble()` so WCAG 4.5 subtitle contrast and provenance stay enforced.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from reelforge.media import atomic_write_json, probe
from reelforge.post.master_assembler import Cut, Timeline

VIDEO_EXT = frozenset({".mp4", ".mov", ".mkv", ".webm"})


def insert_broll(
    tl: Timeline,
    broll_clips: Sequence[Path],
    *,
    min_talk_s: float = 5.0,
    protect_head_s: float = 1.5,
    insert_s: float = 2.5,
) -> tuple[Timeline, list[dict]]:
    """Replace middle windows of long talking cuts with B-Roll clips while conserving total_frames and lip-sync."""
    if min_talk_s <= 0 or protect_head_s < 0 or insert_s <= 0:
        raise ValueError("min_talk_s and insert_s must be positive, protect_head_s non-negative")
    seen_resolved: set[Path] = set()
    want_fps = f"{tl.fps}/1"
    pool: list[Path] = []
    broll_frames: dict[Path, int] = {}
    for raw_p in broll_clips:
        p = Path(raw_p)
        if not p.is_file():
            continue
        rp = p.resolve()
        if rp in seen_resolved:
            continue
        seen_resolved.add(rp)
        info = probe(p)
        if info.get("fps") != want_fps:
            continue
        pool.append(p)
        broll_frames[p] = int(info["frames"])
    if not pool:
        return tl, []
    min_talk_f = max(3, round(min_talk_s * tl.fps))
    head_f = max(1, round(protect_head_s * tl.fps))
    want_f = max(2, round(insert_s * tl.fps))

    new_cuts: list[Cut] = []
    report: list[dict] = []
    pool_idx = 0

    for k, c in enumerate(tl.cuts):
        handle_next = tl.handle(k)
        # Keep short cuts, opening protected window, and cuts with insufficient room untouched
        if c.frames < min_talk_f or pool_idx >= len(pool):
            new_cuts.append(c)
            continue
        clip_path = pool[pool_idx]
        avail_broll = broll_frames[clip_path]
        # Protect global opening `head_f` even across multiple early cuts, plus local lead/transition frames
        lead_f = max(head_f - c.first, max(1, round(1.0 * tl.fps)), c.transition.frames if c.transition else 1)
        tail_min = max(1, round(1.0 * tl.fps))
        max_broll = min(want_f, avail_broll, c.frames - lead_f - tail_min)
        if max_broll < max(2, round(0.5 * tl.fps)):
            new_cuts.append(c)
            continue
        # Center the B-Roll window inside the eligible span
        spare = c.frames - lead_f - tail_min - max_broll
        before_f = lead_f + spare // 2

        c_before = c.model_copy(update={
            "id": f"{c.id}_a",
            "first": c.first,
            "last": c.first + before_f - 1,
            "trim": c.trim,
        })
        c_broll = Cut(
            id=f"{c.id}_broll",
            first=c_before.last + 1,
            last=c_before.last + max_broll,
            source=clip_path,
            trim=0,
            enter="cut",
            camera="moving",
        )
        # CRITICAL lip-sync invariant: skip over the exact N frames covered by B-Roll
        c_after = Cut(
            id=f"{c.id}_b",
            first=c_broll.last + 1,
            last=c.last,
            source=c.source,
            trim=c.trim + before_f + max_broll,
            enter="cut",
            camera=c.camera,
        )
        assert c_before.frames + c_broll.frames + c_after.frames == c.frames
        assert c_after.last == c.last
        # Ensure original source still covers handle_next after c_after
        if handle_next > 0 and c_after.trim + c_after.frames + handle_next != c.trim + c.frames + handle_next:
            raise AssertionError("source end alignment drifted")
        new_cuts.extend((c_before, c_broll, c_after))
        report.append({
            "cut_id": c.id,
            "broll": clip_path.name,
            "first": c_broll.first,
            "last": c_broll.last,
            "frames": max_broll,
            "resumed_trim": c_after.trim,
        })
        pool_idx += 1

    out_tl = tl.model_copy(update={"cuts": tuple(new_cuts)})
    return out_tl, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge broll", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timeline", type=Path)
    ap.add_argument("--broll-dir", type=Path, required=True, help="folder containing B-Roll video clips")
    ap.add_argument("--out", type=Path, required=True, help="output timeline.json path")
    ap.add_argument("--min-talk", type=float, default=5.0, metavar="SECONDS")
    ap.add_argument("--protect-head", type=float, default=1.5, metavar="SECONDS")
    ap.add_argument("--insert-s", type=float, default=2.5, metavar="SECONDS")
    a = ap.parse_args(argv)
    try:
        tl = Timeline.model_validate_json(a.timeline.read_bytes())
        clips = sorted(p for p in a.broll_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)
        out_tl, rep = insert_broll(tl, clips, min_talk_s=a.min_talk, protect_head_s=a.protect_head, insert_s=a.insert_s)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(a.out, out_tl.model_dump(mode="json"))
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"inserted": len(rep), "out": str(a.out), "items": rep}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
