"""16:9 long-form assembly, YouTube chapters export, and clip-first shorts repurposing.

  framecraft longform assemble TIMELINE.json --out FILM.mp4 [--chapters-out chapters.txt]
  framecraft longform chapters TIMELINE.json --out chapters.txt
  framecraft longform repurpose VIDEO.mp4 --out DIR [--count 3] [--seconds 30] [--size 1080x1920]

Repurposing strictly runs `clip` FIRST to extract short segments and THEN `reframe` on each short clip,
preventing multi-gigabyte intermediate CRF-10 files over an entire long-form master.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from framecraft import hardware, memory
from framecraft.audio.words import Words
from framecraft.clip import clipper, reframe
from framecraft.media import atomic_write_json, atomic_write_text
from framecraft.post.master_assembler import Chapter, Timeline, assemble
from framecraft.qa.structure_gate import FORECAST

DEFAULT_PLATFORM = "youtube_longform"
LONGFORM_PRESETS = {"1080p": (1920, 1080), "4k": (3840, 2160)}


def format_timestamp(seconds: float, *, use_hours: bool = False) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if (use_hours or h > 0) else f"{m:02d}:{s:02d}"


def format_chapters(chapters: Sequence[Chapter], *, total_s: float = 0.0) -> str:
    """Format chapters for YouTube descriptions (MM:SS or HH:MM:SS Title)."""
    if not chapters:
        return ""
    use_hours = total_s >= 3600 or any(ch.start_s >= 3600 for ch in chapters)
    lines = [f"{format_timestamp(ch.start_s, use_hours=use_hours)} {ch.title}" for ch in chapters]
    return "\n".join(lines) + "\n"


def chapters_from_timeline(tl: Timeline) -> tuple[Chapter, ...]:
    """Return explicit timeline chapters, or derive chapter markers from cut starts when none are declared."""
    if tl.chapters:
        return tl.chapters
    return tuple(Chapter(title=c.id, start_s=round(c.first / tl.fps, 3)) for c in tl.cuts)


def write_chapters(tl: Timeline, out: Path) -> str:
    """Write YouTube `chapters.txt` from a Timeline and return its text."""
    chs = chapters_from_timeline(tl)
    text = format_chapters(chs, total_s=tl.total_frames / tl.fps)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out, text)
    return text


def assemble_longform(
    tl: Timeline,
    out: Path,
    *,
    chapters_out: Path | None = None,
    font: str | None = None,
    encoder: str = hardware.SOFTWARE,
    draft: bool = False,
) -> dict:
    """Assemble a 16:9 multi-chapter long-form video and emit YouTube chapters.txt."""
    ratio = tl.width / tl.height
    if abs(ratio - 16 / 9) >= 0.02:
        raise ValueError(f"longform expects 16:9 dimensions (e.g. 1920x1080 or 3840x2160), got {tl.width}x{tl.height}")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    made = assemble(tl, out, font=font, encoder=encoder, draft=draft)
    ch_path = Path(chapters_out) if chapters_out else out.with_name("chapters.txt")
    ch_text = write_chapters(tl, ch_path)
    return made | {
        "aspect_ratio": "16:9",
        "chapters_file": str(ch_path),
        "chapters_count": len(chapters_from_timeline(tl)),
        "chapters_preview": ch_text.splitlines()[:10],
        "default_platform": DEFAULT_PLATFORM,
    }


def repurpose_to_shorts(
    video: Path,
    out_dir: Path,
    *,
    count: int = 3,
    seconds: float = 30.0,
    width: int = 1080,
    height: int = 1920,
    words: Words | None = None,
    copy_clip: bool = False,
) -> dict:
    """Extract top short clips FIRST (`clipper.clip`), then 9:16 reframe EACH short clip (`reframe.reframe`).

    Never reframes the entire long-form source video directly, avoiding multi-GB intermediate temp files.
    """
    video, out_dir = Path(video), Path(out_dir)
    clips_dir = out_dir / "clips"
    shorts_dir = out_dir / "shorts"
    shorts_dir.mkdir(parents=True, exist_ok=True)
    # Step 1: clip FIRST (small short segments only)
    clipped = clipper.clip(video, clips_dir, count=count, seconds=seconds, words=words, copy=copy_clip)
    # Step 2: reframe EACH extracted short clip to 9:16
    shorts: list[dict] = []
    for row in clipped["clips"]:
        clip_path = clips_dir / row["out_path"]
        short_name = f"short_{row['rank']:02d}.mp4"
        short_path = shorts_dir / short_name
        ref = reframe.reframe(clip_path, short_path, width=width, height=height)
        shorts.append({
            "rank": row["rank"],
            "source_clip": str(clip_path.relative_to(out_dir).as_posix()),
            "short_video": str(short_path.relative_to(out_dir).as_posix()),
            "start_s": row["start_s"],
            "end_s": row["end_s"],
            "score": row["score"],
            "reason": row["reason"],
            "reframe": {k: v for k, v in ref.items() if k != "path"},
        })
    report = {
        "source": video.name,
        "order": ["clip", "reframe"],
        "target_size": f"{width}x{height}",
        "shorts": shorts,
        "forecast": dict(FORECAST),
    }
    atomic_write_json(out_dir / "longform_shorts_report.json", report)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft longform", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_asm = sub.add_parser("assemble", help="assemble a 16:9 multi-chapter master and write chapters.txt")
    p_asm.add_argument("timeline", type=Path)
    p_asm.add_argument("--out", type=Path, required=True)
    p_asm.add_argument("--chapters-out", type=Path, help="output path for YouTube chapters.txt (default: sibling chapters.txt)")
    p_asm.add_argument("--encoder", choices=(hardware.SOFTWARE, "auto"), default=hardware.SOFTWARE)
    p_asm.add_argument("--draft", action="store_true")
    memory.add_option(p_asm)

    p_ch = sub.add_parser("chapters", help="export YouTube chapters.txt from a timeline.json")
    p_ch.add_argument("timeline", type=Path)
    p_ch.add_argument("--out", type=Path, required=True)

    p_rep = sub.add_parser("repurpose", help="clip first, then 9:16 reframe each short clip (zero full-video intermediate)")
    p_rep.add_argument("video", type=Path)
    p_rep.add_argument("--out", type=Path, required=True)
    p_rep.add_argument("--count", type=int, default=3)
    p_rep.add_argument("--seconds", type=float, default=30.0)
    p_rep.add_argument("--size", default="1080x1920", help="9:16 target size")
    p_rep.add_argument("--words", type=Path, help="optional words.json for clip boundary snapping")
    p_rep.add_argument("--copy", action="store_true", help="stream-copy clips before reframing")
    memory.add_option(p_rep)

    a = ap.parse_args(argv)
    try:
        if hasattr(a, "memory_profile"):
            memory.use(a.memory_profile)
        if a.subcmd == "assemble":
            tl = Timeline.model_validate_json(a.timeline.read_bytes())
            r = assemble_longform(tl, a.out, chapters_out=a.chapters_out, encoder=a.encoder, draft=a.draft)
        elif a.subcmd == "chapters":
            tl = Timeline.model_validate_json(a.timeline.read_bytes())
            text = write_chapters(tl, a.out)
            r = {"chapters_file": str(a.out), "chapters_count": len(text.splitlines())}
        else:
            w, h = map(int, a.size.lower().split("x"))
            words = Words.model_validate_json(a.words.read_bytes()) if a.words else None
            r = repurpose_to_shorts(a.video, a.out, count=a.count, seconds=a.seconds, width=w, height=h, words=words, copy_clip=a.copy)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
