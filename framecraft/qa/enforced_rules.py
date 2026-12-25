"""Mechanically enforced rules converted from prose docs/skills + live JSON Schema export.

  framecraft lint-rules --prompt "TEXT" [--web-dir DIR] [--brief BRIEF.json]
  framecraft schema brief | timeline | job | words

Turns recurring agent errors (schema guessing, quality-word prompt bloat, non-deterministic JS calls in web_renderer) into executable checks.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

# Quality-filler words that add noise without physical cause (from image-keyframe-craft)
BANNED_PROMPT_WORDS = (
    "8k", "4k", "uhd", "masterpiece", "best quality", "ultra detailed", "hyperrealistic",
    "photorealistic", "trending on artstation", "award winning", "unreal engine 5",
)
HYPE_CLAIMS = (
    "guaranteed viral", "100m views", "million views guaranteed", "guaranteed views",
    "破億保證", "保證爆款", "必破億",
)
_BANNED_RX = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BANNED_PROMPT_WORDS) + r")\b", re.I)
_HYPE_RX = re.compile("|".join(re.escape(w) for w in HYPE_CLAIMS), re.I)
_MULTI_MOTION_RX = re.compile(r"\bthen\b.+\bthen\b", re.I)

# Non-deterministic JS/React APIs banned in CPU-deterministic web_renderer (from threejs-shader-motion)
_NONDET_JS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Date", re.compile(r"\b(?:Date\.now|new\s+Date)\s*\(")),
    ("Math.random", re.compile(r"\bMath\.random\s*\(")),
    ("requestAnimationFrame", re.compile(r"\brequestAnimationFrame\s*\(")),
    ("useFrame", re.compile(r"\buseFrame\s*\(")),
)
_JS_COMMENT_RX = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")


def lint_prompt(prompt: str, *, cause: str = "") -> dict[str, Any]:
    """Check a shot prompt for banned quality-word filler, unverified view hype, and multi-motion clutter."""
    fails: list[str] = []
    warnings: list[str] = []
    text = prompt.strip()
    if not text:
        fails.append("PROMPT_EMPTY: prompt is empty")
    if hits := sorted({m.group(0).lower() for m in _BANNED_RX.finditer(text)}):
        fails.append(f"PROMPT_FILLER_WORDS: remove non-physical quality filler {hits}")
    if hype := sorted({m.group(0).lower() for m in _HYPE_RX.finditer(text)}):
        fails.append(f"UNVERIFIED_VIEW_CLAIM: remove hype/view guarantee {hype}")
    if _MULTI_MOTION_RX.search(text):
        warnings.append("MULTI_MOTION_CHAIN: prompt chains multiple 'then' actions; keep one motion per shot")
    if cause is not None and not cause.strip() and len(text.split()) >= 4:
        warnings.append("MISSING_PHYSICAL_CAUSE: name the physical force causing motion (wind, gravity, hand, pour)")
    return {"verdict": "FAIL" if fails else "PASS", "fails": fails, "warnings": warnings}


def lint_web_renderer(root: Path | None = None) -> dict[str, Any]:
    """Scan JS/TS/JSX/TSX/MJS shader & renderer files for non-deterministic APIs (Date, Math.random, rAF, useFrame)."""
    target = Path(root) if root else Path(__file__).resolve().parents[1] / "backends" / "web_renderer"
    fails: list[str] = []
    scanned: list[str] = []
    if not target.is_dir():
        return {"verdict": "FAIL", "scanned": 0, "fails": [f"DIR_NOT_FOUND: {target}"]}
    for p in sorted(target.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"}:
            continue
        if {"node_modules", "vendor"} & set(p.parts):
            continue
        rel = p.relative_to(target).as_posix()
        scanned.append(rel)
        stripped = _JS_COMMENT_RX.sub("", p.read_text(encoding="utf-8", errors="replace"))
        for api, rx in _NONDET_JS_PATTERNS:
            if rx.search(stripped):
                fails.append(f"NONDETERMINISTIC_API: {rel} uses {api} (every frame must be a pure function of frame index)")
    return {"verdict": "FAIL" if fails else "PASS", "scanned": len(scanned), "files": scanned, "fails": fails}


def lint_brief(brief_path: Path) -> dict[str, Any]:
    """Validate Brief Pydantic schema + run prompt/cause/hype rules on every hook and shot."""
    from framecraft.pipeline.autopilot import Brief

    raw = json.loads(Path(brief_path).read_text(encoding="utf-8"))
    brief = Brief.model_validate(raw)
    fails: list[str] = []
    warnings: list[str] = []
    if hype := sorted({m.group(0).lower() for m in _HYPE_RX.finditer(json.dumps(raw, ensure_ascii=False))}):
        fails.append(f"UNVERIFIED_VIEW_CLAIM: brief contains {hype}")
    for i, s in enumerate([*brief.hooks, *brief.shots]):
        label = f"hook[{i}]" if i < len(brief.hooks) else f"shot[{i - len(brief.hooks)}]"
        r = lint_prompt(s.picture, cause=s.cause)
        fails += [f"{label}: {f}" for f in r["fails"]]
        warnings += [f"{label}: {w}" for w in r["warnings"]]
    return {"verdict": "FAIL" if fails else "PASS", "fails": fails, "warnings": warnings}


def export_schema(name: str) -> dict[str, Any]:
    """Return the authoritative Pydantic JSON Schema so agents never guess field names from prose."""
    key = name.strip().lower()
    if key == "brief":
        from framecraft.pipeline.autopilot import Brief
        return Brief.model_json_schema()
    if key == "timeline":
        from framecraft.post.master_assembler import Timeline
        return Timeline.model_json_schema()
    if key == "job":
        from framecraft.backends.base import JobSpec
        return JobSpec.model_json_schema()
    if key == "words":
        from framecraft.audio.words import Words
        return Words.model_json_schema()
    raise ValueError(f"unknown schema {name!r}; choose brief, timeline, job or words")


def main_schema(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft schema", description="Print authoritative JSON Schema for FrameCraft specs.")
    ap.add_argument("target", choices=("brief", "timeline", "job", "words"))
    ap.add_argument("--out", type=Path, help="optional file to write schema JSON to")
    a = ap.parse_args(argv)
    schema = export_schema(a.target)
    text = json.dumps(schema, ensure_ascii=False, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft lint-rules", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", help="lint a shot prompt string")
    ap.add_argument("--cause", default="", help="physical cause accompanying --prompt")
    ap.add_argument("--brief", type=Path, help="validate and lint a brief.json")
    ap.add_argument("--web-dir", type=Path, help="scan a web_renderer JS/TS folder for non-deterministic APIs")
    ap.add_argument("--all", action="store_true", help="check built-in web_renderer determinism")
    a = ap.parse_args(argv)
    report: dict[str, Any] = {}
    fails: list[str] = []
    try:
        if a.prompt is not None:
            report["prompt"] = r = lint_prompt(a.prompt, cause=a.cause)
            fails += r["fails"]
        if a.brief:
            report["brief"] = r = lint_brief(a.brief)
            fails += r["fails"]
        if a.web_dir or a.all or not report:
            report["web_renderer"] = r = lint_web_renderer(a.web_dir)
            fails += r["fails"]
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report["verdict"] = "FAIL" if fails else "PASS"
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
