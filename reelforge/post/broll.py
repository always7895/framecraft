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
import re
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

from reelforge.cache import atomic_cache_write
from reelforge.media import atomic_write_json, conform, is_media, probe, sha256_file
from reelforge.post.master_assembler import Cut, Timeline

VIDEO_EXT = frozenset({".mp4", ".mov", ".mkv", ".webm"})
_ASCII_TOK = re.compile(r"[a-z0-9]{2,}")
_CJK_RUN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
_CAMEL_BOUND = re.compile(r"([a-z0-9])([A-Z])")


def _semantic_tokens(text: str, *, allow_single_cjk: bool = False) -> set[str]:
    """Extract lowercase ASCII tokens (splitting CamelCase) and CJK bigrams/runs for lightweight semantic B-Roll matching."""
    expanded = _CAMEL_BOUND.sub(r"\1 \2", text)
    low = expanded.lower()
    toks = set(_ASCII_TOK.findall(low))
    for run in _CJK_RUN.findall(low):
        if len(run) >= 2:
            toks.add(run)
            for i in range(len(run) - 1):
                toks.add(run[i:i + 2])
            if allow_single_cjk:
                toks.update(run)
        elif allow_single_cjk:
            toks.add(run)
    return toks


def _semantic_score(orig_clip_path: Path, query_tokens: set[str], single_cjk_keywords: set[str] | None = None) -> int:
    if not query_tokens and not single_cjk_keywords:
        return 0
    stem = orig_clip_path.stem.replace("_", " ").replace("-", " ")
    clip_toks = _semantic_tokens(stem, allow_single_cjk=bool(single_cjk_keywords))
    score = len(clip_toks & query_tokens)
    if single_cjk_keywords:
        score += len(set(stem) & single_cjk_keywords)
    return score


def insert_broll(
    tl: Timeline,
    broll_clips: Sequence[Path],
    *,
    min_talk_s: float = 5.0,
    protect_head_s: float = 1.5,
    insert_s: float = 2.5,
    keywords: Sequence[str] | None = None,
    transcript_text: str = "",
    auto_conform: bool = False,
    work_dir: Path | None = None,
) -> tuple[Timeline, list[dict]]:
    """Replace middle windows of long talking cuts with B-Roll clips while conserving total_frames and lip-sync.

    Optional semantic scoring matches `keywords` / `transcript_text` against original B-Roll filenames.
    When `auto_conform=True`, clips whose FPS differs from `tl.fps` are atomically conformed instead of skipped.
    """
    if min_talk_s <= 0 or protect_head_s < 0 or insert_s <= 0:
        raise ValueError("min_talk_s and insert_s must be positive, protect_head_s non-negative")
    seen_resolved: set[Path] = set()
    want_fps = f"{tl.fps}/1"
    pool: list[Path] = []
    orig_paths: dict[Path, Path] = {}
    broll_frames: dict[Path, int] = {}
    conformed_flags: dict[Path, bool] = {}
    cache_dir = Path(work_dir) if work_dir is not None else (Path(tempfile.gettempdir()) / "reelforge_broll_conform")
    for raw_p in broll_clips:
        p = Path(raw_p)
        if not p.is_file() or not is_media(p):
            continue
        rp = p.resolve()
        if rp in seen_resolved:
            continue
        seen_resolved.add(rp)
        try:
            info = probe(p)
        except Exception:
            continue
        if int(info.get("width", 0)) <= 0 or int(info.get("height", 0)) <= 0 or int(info.get("frames", 0)) < 2:
            continue
        use_p = p
        was_conformed = False
        if info.get("fps") != want_fps:
            if not auto_conform:
                continue
            src_num, src_den = map(int, str(info["fps"]).split("/"))
            src_fps = max(1e-6, src_num / max(1, src_den))
            est_frames = max(2, int(round(int(info["frames"]) * tl.fps / src_fps)))
            cache_dir.mkdir(parents=True, exist_ok=True)
            key = sha256_file(p)[:12]
            conformed_p = cache_dir / f"{p.stem}.{key}.{tl.width}x{tl.height}_{tl.fps}fps.mp4"
            if not conformed_p.is_file():
                atomic_cache_write(
                    conformed_p,
                    lambda tmp, src=p, n=est_frames: conform(src, tmp, tl.width, tl.height, tl.fps, n, in_s=0.0, hold=True),
                )
            info = probe(conformed_p)
            use_p = conformed_p
            was_conformed = True
        pool.append(use_p)
        orig_paths[use_p] = p
        broll_frames[use_p] = int(info["frames"])
        conformed_flags[use_p] = was_conformed
    if not pool:
        return tl, []
    single_cjk_kw = {k.strip() for k in (keywords or ()) if len(k.strip()) == 1 and _CJK_RUN.fullmatch(k.strip())}
    base_query = _semantic_tokens(" ".join(keywords or ()) + " " + transcript_text)
    behind_spans = [(card.first, card.last) for card in tl.cards if card.layer == "behind_subject"]
    min_talk_f = max(3, round(min_talk_s * tl.fps))
    head_f = max(1, round(protect_head_s * tl.fps))
    want_f = max(2, round(insert_s * tl.fps))

    new_cuts: list[Cut] = []
    report: list[dict] = []
    available: list[Path] = list(pool)

    for k, c in enumerate(tl.cuts):
        handle_next = tl.handle(k)
        # Keep short cuts, opening protected window, and cuts with insufficient room untouched
        if c.frames < min_talk_f or not available:
            new_cuts.append(c)
            continue
        cut_query = base_query | _semantic_tokens(c.id.replace("_", " ").replace("-", " "))
        best_idx = 0
        if cut_query or single_cjk_kw:
            best_score = -1
            for idx_c, cand in enumerate(available):
                sc = _semantic_score(orig_paths[cand], cut_query, single_cjk_kw)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx_c
        clip_path = available[best_idx]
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
        br_first = c.first + before_f
        br_last = br_first + max_broll - 1
        # Never insert matte-less B-Roll over a behind_subject card span (preserves Timeline._conserve invariant)
        if any(a <= br_last and br_first <= b for a, b in behind_spans):
            new_cuts.append(c)
            continue
        available.pop(best_idx)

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
        # CRITICAL lip-sync invariant: skip over the exact N frames covered by B-Roll while preserving matte/cadence/sha256
        c_after = c.model_copy(update={
            "id": f"{c.id}_b",
            "first": c_broll.last + 1,
            "last": c.last,
            "trim": c.trim + before_f + max_broll,
            "enter": "cut",
            "transition": None,
        })
        assert c_before.frames + c_broll.frames + c_after.frames == c.frames
        assert c_after.last == c.last
        # Ensure original source still covers handle_next after c_after
        if handle_next > 0 and c_after.trim + c_after.frames + handle_next != c.trim + c.frames + handle_next:
            raise AssertionError("source end alignment drifted")
        new_cuts.extend((c_before, c_broll, c_after))
        orig_p = orig_paths[clip_path]
        report.append({
            "cut_id": c.id,
            "broll": orig_p.name,
            "source_path": str(orig_p),
            "source_sha256": sha256_file(orig_p),
            "first": c_broll.first,
            "last": c_broll.last,
            "frames": max_broll,
            "resumed_trim": c_after.trim,
            "semantic_score": _semantic_score(orig_p, cut_query, single_cjk_kw),
            "auto_conformed": conformed_flags.get(clip_path, False),
        })

    out_tl = Timeline.model_validate(tl.model_dump(mode="python") | {"cuts": tuple(new_cuts)})
    return out_tl, report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge broll", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timeline", type=Path)
    ap.add_argument("--broll-dir", type=Path, required=True, help="folder containing B-Roll video clips")
    ap.add_argument("--out", type=Path, required=True, help="output timeline.json path")
    ap.add_argument("--min-talk", type=float, default=5.0, metavar="SECONDS")
    ap.add_argument("--protect-head", type=float, default=1.5, metavar="SECONDS")
    ap.add_argument("--insert-s", type=float, default=2.5, metavar="SECONDS")
    ap.add_argument("--keywords", default="", help="comma-separated semantic keywords for B-Roll matching")
    ap.add_argument("--transcript", type=Path, default=None, help="optional transcript/text file for semantic B-Roll scoring")
    ap.add_argument("--auto-conform", action="store_true", help="automatically conform B-Roll clips whose FPS differs from the timeline")
    a = ap.parse_args(argv)
    try:
        tl = Timeline.model_validate_json(a.timeline.read_bytes())
        clips = sorted(p for p in a.broll_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)
        kw = [x.strip() for x in a.keywords.split(",") if x.strip()] if a.keywords else None
        tr_txt = a.transcript.read_text(encoding="utf-8") if a.transcript and a.transcript.is_file() else ""
        out_tl, rep = insert_broll(
            tl, clips, min_talk_s=a.min_talk, protect_head_s=a.protect_head, insert_s=a.insert_s,
            keywords=kw, transcript_text=tr_txt, auto_conform=a.auto_conform,
            work_dir=a.out.parent / "broll_conformed" if a.auto_conform else None,
        )
        a.out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(a.out, out_tl.model_dump(mode="json"))
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"inserted": len(rep), "out": str(a.out), "items": rep}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
