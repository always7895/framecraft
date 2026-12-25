"""Anti-repetition visual rhythm & scroll-stop pacing gate (pre-render Brief OR finished MP4).

  framecraft rhythm VIDEO.mp4 [--timeline TIMELINE.json] [--preset viral_short|documentary]
  framecraft rhythm --brief BRIEF.json [--preset viral_short|documentary]

Catches the visual monotony defect where a short film repeats the same subject/scene for >45% of its runtime or >2 cuts in a row.
Every forecast remains UNVERIFIED: structure and variety metrics do not predict platform views.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from framecraft.backends.base import Strict
from framecraft.media import decode, probe
from framecraft.qa.structure_gate import FORECAST, detect_cuts, motion, rhythm
from framecraft.qa.vqa_gate import SMALL

PresetName = Literal["viral_short", "documentary"]


class RhythmPolicy(Strict):
    max_consecutive_same: int = Field(default=2, ge=1)
    max_dominant_share: float = Field(default=0.45, gt=0, le=1.0)
    min_variety_entropy: float = Field(default=0.55, ge=0, le=1.0)
    min_rhythm_cv: float = Field(default=0.15, ge=0)
    max_median_shot_s: float = Field(default=3.0, gt=0)
    max_total_s: float = Field(default=45.0, gt=0)
    min_opening_motion_mad: float = Field(default=1.0, ge=0)
    single_subject_ok: bool = False


PRESETS: dict[PresetName, RhythmPolicy] = {
    "viral_short": RhythmPolicy(max_consecutive_same=2, max_dominant_share=0.45, min_variety_entropy=0.55, min_rhythm_cv=0.15, max_median_shot_s=2.6, max_total_s=35.0),
    "documentary": RhythmPolicy(max_consecutive_same=3, max_dominant_share=0.60, min_variety_entropy=0.40, min_rhythm_cv=0.10, max_median_shot_s=4.5, max_total_s=90.0),
}


_STOP = {"the", "and", "with", "from", "into", "shot", "close", "wide", "frame", "light", "camera"}


def _subject_key(text: str) -> str:
    """Normalize a shot's primary visual subject key when no explicit subject tag is provided."""
    tokens = [t for t in re.findall(r"[a-z]{3,}|[\u4e00-\u9fff]{2,}", text.lower()) if t not in _STOP]
    return "_".join(tokens[:3]) if tokens else "unknown"


def analyze_sequence(labels: Sequence[str], durations_s: Sequence[float], policy: RhythmPolicy) -> dict[str, Any]:
    """Pure-math variety, repetition, and pacing audit over shot labels and durations."""
    if len(labels) != len(durations_s) or not labels:
        raise ValueError("labels and durations_s must be non-empty and equal length")
    total_s = float(sum(durations_s))
    n = len(labels)

    # Longest consecutive run of identical label
    max_run, cur_run, max_run_label = 1, 1, labels[0]
    for prev, cur in zip(labels, labels[1:]):
        if cur == prev:
            cur_run += 1
            if cur_run > max_run:
                max_run, max_run_label = cur_run, cur
        else:
            cur_run = 1

    # Time share per label
    time_by: dict[str, float] = {}
    for lab, dur in zip(labels, durations_s):
        time_by[lab] = time_by.get(lab, 0.0) + float(dur)
    dom_label, dom_s = max(time_by.items(), key=lambda kv: kv[1])
    dom_share = dom_s / max(total_s, 1e-6)

    # Normalized Shannon entropy of visual time shares (0 = 100% monochrome repetition, 1 = balanced variety)
    k = len(time_by)
    if k <= 1:
        entropy = 0.0
    else:
        probs = [s / max(total_s, 1e-6) for s in time_by.values() if s > 0]
        entropy = -sum(p * math.log(p) for p in probs) / math.log(k)

    arr = np.asarray(durations_s, dtype=np.float64)
    cv = float(arr.std() / arr.mean()) if arr.mean() > 0 else 0.0
    med_s = float(np.median(arr))

    fails: list[str] = []
    warnings: list[str] = []
    if not policy.single_subject_ok and n >= 4:
        if max_run > policy.max_consecutive_same:
            fails.append(f"CONSECUTIVE_SUBJECT_REPEAT: {max_run} consecutive cuts of {max_run_label!r} (max {policy.max_consecutive_same})")
        if dom_share > policy.max_dominant_share:
            fails.append(f"SUBJECT_DOMINANCE_MONOTONY: {dom_label!r} takes {dom_share:.0%} of runtime (max {policy.max_dominant_share:.0%})")
        if entropy < policy.min_variety_entropy:
            warnings.append(f"LOW_VISUAL_VARIETY: normalized entropy {entropy:.2f} below {policy.min_variety_entropy:.2f}")
    if n >= 3 and cv < policy.min_rhythm_cv:
        warnings.append(f"METRONOME_PACING: shot length CV {cv:.3f} below {policy.min_rhythm_cv:.2f}")
    if med_s > policy.max_median_shot_s:
        warnings.append(f"SLOW_SHOT_PACE: median shot {med_s:.2f}s exceeds preset target {policy.max_median_shot_s:.2f}s")
    if total_s > policy.max_total_s:
        warnings.append(f"OVER_PRESET_LENGTH: total {total_s:.1f}s exceeds preset target {policy.max_total_s:.1f}s")

    return {
        "shots": n,
        "total_s": round(total_s, 2),
        "unique_clusters": k,
        "max_consecutive_same": max_run,
        "max_consecutive_label": max_run_label,
        "dominant_label": dom_label,
        "dominant_share": round(dom_share, 3),
        "variety_entropy": round(entropy, 3),
        "rhythm_cv": round(cv, 3),
        "median_shot_s": round(med_s, 2),
        "cluster_counts": dict(Counter(labels)),
        "fails": fails,
        "warnings": warnings,
        "verdict": "FAIL" if fails else "PASS",
        "forecast": FORECAST,
    }


def _cluster_shot_frames(shot_frames: list[np.ndarray], corr_threshold: float = 0.88) -> list[str]:
    """Cluster visually near-duplicate shots using HSV color + luminance histograms (offline, zero model)."""
    hists: list[np.ndarray] = []
    for f in shot_frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
        cv2.normalize(h, h)
        hists.append(h.ravel())
    reps: list[np.ndarray] = []
    labels: list[str] = []
    for h in hists:
        matched = None
        for idx, rep in enumerate(reps):
            if float(cv2.compareHist(h, rep, cv2.HISTCMP_CORREL)) >= corr_threshold:
                matched = f"cluster_{idx}"
                break
        if matched is None:
            matched = f"cluster_{len(reps)}"
            reps.append(h)
        labels.append(matched)
    return labels


def check_brief(brief_path: Path, preset: PresetName = "viral_short", policy: RhythmPolicy | None = None) -> dict[str, Any]:
    """Pre-render anti-repetition & pacing check directly on a FrameCraft brief.json."""
    from framecraft.pipeline.autopilot import Brief

    raw = json.loads(Path(brief_path).read_text(encoding="utf-8"))
    brief = Brief.model_validate(raw)
    pol = policy or PRESETS[preset]
    shots = [brief.hooks[0], *brief.shots]
    labels = []
    durs = []
    for s in shots:
        tag = s.params.get("subject_tag") or s.params.get("effect") or _subject_key(s.picture)
        labels.append(str(tag))
        durs.append(float(s.seconds))
    return {"source": Path(brief_path).name, "preset": preset, **analyze_sequence(labels, durs, pol)}


def check_video(video_path: Path, *, timeline_path: Path | None = None, preset: PresetName = "viral_short", policy: RhythmPolicy | None = None) -> dict[str, Any]:
    """Post-render visual anti-repetition & scroll-stop opening motion audit on a real MP4."""
    pol = policy or PRESETS[preset]
    info = probe(video_path)
    num, den = map(int, info["fps"].split("/"))
    fps = num / den
    size = SMALL if info["width"] <= info["height"] else SMALL[::-1]
    bgr = np.stack(list(decode(video_path, *size, gray=False)))
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in bgr])
    if timeline_path:
        from framecraft.post.master_assembler import Timeline
        tl = Timeline.model_validate_json(Path(timeline_path).read_bytes())
        spans = [(c.first, c.last) for c in tl.cuts]
    else:
        cuts = detect_cuts(gray)
        edges = [0, *cuts, len(gray)]
        spans = [(a, b - 1) for a, b in zip(edges, edges[1:]) if b > a]

    mids = [bgr[(a + b) // 2] for a, b in spans]
    labels = _cluster_shot_frames(mids)
    durs = [(b - a + 1) / fps for a, b in spans]
    res = analyze_sequence(labels, durs, pol)

    # Opening 1.5s scroll-stop kinetic check
    m = motion(gray)
    hook_n = min(len(m), max(2, round(1.5 * fps)))
    opening_mad = round(float(m[1:hook_n].mean()), 3)
    res["opening_1_5s_motion_mad"] = opening_mad
    res["rhythm_detail"] = rhythm([a for a, _ in spans[1:]], len(gray), fps)
    if opening_mad < pol.min_opening_motion_mad:
        res["warnings"].append(f"LOW_OPENING_ENERGY: first 1.5s mean motion {opening_mad:.2f} below {pol.min_opening_motion_mad:.2f}")
    return {"source": Path(video_path).name, "preset": preset, **res}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft rhythm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, nargs="?", help="video file to analyze")
    ap.add_argument("--brief", type=Path, help="pre-render brief.json to analyze")
    ap.add_argument("--timeline", type=Path, help="optional timeline.json for exact cut boundaries")
    ap.add_argument("--preset", choices=("viral_short", "documentary"), default="viral_short")
    ap.add_argument("--single-subject-ok", action="store_true", help="opt out of monotony fails for intentional single-subject films")
    a = ap.parse_args(argv)
    try:
        pol = PRESETS[a.preset].model_copy(update={"single_subject_ok": a.single_subject_ok})
        if a.brief:
            out = check_brief(a.brief, preset=a.preset, policy=pol)
        elif a.video:
            out = check_video(a.video, timeline_path=a.timeline, preset=a.preset, policy=pol)
        else:
            ap.error("provide VIDEO or --brief BRIEF.json")
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 1 if out["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
