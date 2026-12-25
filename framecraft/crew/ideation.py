"""Four-role multi-agent creative ideation pipeline (Director, Hook Strategist, Screenwriter, Shot Producer).

  framecraft ideate --topic "How Optical Fibers Trap Light" --track explainer_edu --format short --out DIR
  framecraft ideate --topic "How Bridges Survive Wind" --track long_doc --format long --seconds 120 --out DIR

Runs offline via deterministic track templates and optionally enhances dialogue/visual beats via LocalLLMRouter
when `--use-llm` is passed. Outputs a validated `brief.json` (strictly 2 A/B hooks), a 3+ axis `hook_axes.json`
compatible with `structure_gate.hook_matrix()`, and a shot-by-shot multi-engine prompt pack (`storyboard_pack.json`).
All performance projections stay strictly `UNVERIFIED`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

from framecraft.media import atomic_write_json
from framecraft.pipeline.autopilot import Brief
from framecraft.qa.declarative_eval import load_suite
from framecraft.qa.enforced_rules import lint_brief, lint_prompt
from framecraft.qa.structure_gate import FORECAST, hook_matrix
from framecraft.qa.visual_rhythm_gate import PRESETS, check_brief

FormatName = Literal["short", "long"]
TrackName = Literal[
    "short_drama",
    "product_craft",
    "model_lifestyle",
    "explainer_edu",
    "unboxing_review",
    "long_doc",
]

TRACK_SPECS: dict[TrackName, dict[str, Any]] = {
    "short_drama": {
        "lut": "warm_film",
        "suite": "short_drama",
        "characters": [
            {"id": "lead", "name": "Alex", "look": "charcoal wool coat, short dark hair, warm practical rim light"},
            {"id": "rival", "name": "Sam", "look": "olive utility jacket, silver watch, cool window backlight"},
        ],
        "beats": [
            ("cold_open_conflict", "close_reaction", 0.14, "caustics", "center", "cut", ("lead",)),
            ("inciting_reveal", "prop_evidence", 0.18, "ribbons", "top", "whip", ("lead", "rival")),
            ("confrontation_shift", "over_shoulder", 0.24, "network", "bottom", "dip_dark", ("rival",)),
            ("turning_point", "hands_action", 0.20, "nebula", "center", "glitch_cut", ("lead",)),
            ("cliffhanger_beat", "wide_resolution", 0.24, "caustics", "bottom", "zoom", ("lead", "rival")),
        ],
    },
    "product_craft": {
        "lut": "warm_film",
        "suite": "commercial_brand",
        "characters": [],
        "beats": [
            ("tactile_hook", "raw_material_macro", 0.13, "caustics", "center", "cut", ()),
            ("tool_contact", "workshop_hands", 0.17, "ribbons", "top", "whip", ()),
            ("structural_detail", "mechanism_close", 0.24, "network", "bottom", "match_zoom", ()),
            ("surface_finish", "light_sweep", 0.20, "nebula", "center", "luma_wipe", ()),
            ("hero_showcase", "finished_object", 0.26, "caustics", "bottom", "dip_dark", ()),
        ],
    },
    "model_lifestyle": {
        "lut": "warm_film",
        "suite": "general_creative",
        "characters": [
            {"id": "host", "name": "Maya", "look": "linen overshirt, natural daylight, relaxed posture"},
        ],
        "beats": [
            ("motion_entrance", "street_stride", 0.14, "ribbons", "top", "cut", ("host",)),
            ("detail_glance", "fabric_texture", 0.18, "caustics", "bottom", "slide_cover", ("host",)),
            ("environment_shift", "cafe_window", 0.23, "nebula", "center", "luma_wipe", ("host",)),
            ("routine_action", "hands_prop", 0.21, "network", "bottom", "whip", ("host",)),
            ("golden_outro", "wide_silhouette", 0.24, "ribbons", "top", "dip_dark", ("host",)),
        ],
    },
    "explainer_edu": {
        "lut": "cool_tech",
        "suite": "tech_explainer",
        "characters": [],
        "beats": [
            ("paradox_hook", "phenomenon_demo", 0.13, "network", "center", "cut", ()),
            ("intuition_gap", "common_model", 0.18, "ribbons", "top", "whip", ()),
            ("core_mechanism", "diagram_flow", 0.25, "caustics", "center", "match_zoom", ()),
            ("real_world_case", "field_example", 0.20, "nebula", "bottom", "slide_cover", ()),
            ("mental_model_recap", "summary_loop", 0.24, "network", "center", "zoom", ()),
        ],
    },
    "unboxing_review": {
        "lut": "cool_tech",
        "suite": "general_creative",
        "characters": [],
        "beats": [
            ("seal_break_hook", "package_closeup", 0.13, "caustics", "top", "cut", ()),
            ("contents_spread", "overhead_layflat", 0.19, "ribbons", "bottom", "slide_cover", ()),
            ("hands_on_test", "stress_action", 0.25, "network", "center", "whip", ()),
            ("tradeoff_closeup", "flaw_inspection", 0.19, "nebula", "top", "glitch_cut", ()),
            ("verdict_frame", "desk_setup", 0.24, "caustics", "bottom", "dip_dark", ()),
        ],
    },
    "long_doc": {
        "lut": "warm_film",
        "suite": "documentary",
        "characters": [],
        "beats": [
            ("prologue_question", "establishing_wide", 0.12, "nebula", "top", "cut", ()),
            ("historical_context", "archival_plate", 0.18, "ribbons", "bottom", "dip_dark", ()),
            ("field_investigation", "site_tracking", 0.22, "caustics", "bottom", "luma_wipe", ()),
            ("technical_breakdown", "cross_section", 0.20, "network", "top", "match_zoom", ()),
            ("human_impact", "environment_detail", 0.15, "ribbons", "bottom", "slide_cover", ()),
            ("epilogue_reflection", "horizon_pullback", 0.13, "nebula", "center", "dip_dark", ()),
        ],
    },
}


def _director_plan(topic: str, track: TrackName, fmt: FormatName, seconds: float, fps: int) -> dict[str, Any]:
    spec = TRACK_SPECS[track]
    width, height = (1920, 1080) if fmt == "long" else (1080, 1920)
    platforms = ("youtube_longform",) if fmt == "long" else ("all",)
    beats = spec["beats"]
    total_frames = max(len(beats) * fps, round(seconds * fps))
    # Cap individual BriefShot duration to <= 60s by splitting long beats into sub-shots when needed
    expanded: list[dict[str, Any]] = []
    for role, subj, weight, effect, pos, trans, chars in beats:
        target_s = max(1.5, seconds * weight)
        parts = max(1, int((target_s + 44.9) // 45.0))
        for p in range(parts):
            tag = subj if parts == 1 else f"{subj}_p{p + 1}"
            expanded.append({
                "role": role if parts == 1 else f"{role}_{p + 1}",
                "subject": tag,
                "seconds": round(target_s / parts, 3),
                "effect": effect,
                "card_position": pos,
                "transition": trans if p == 0 else "dip_dark",
                "characters": chars,
                "chapter_title": role.replace("_", " ").title() if p == 0 else "",
            })
    # Snap frame totals cleanly
    frames = [max(fps, round(b["seconds"] * fps)) for b in expanded]
    diff = total_frames - sum(frames)
    if frames[-1] + diff >= fps and (frames[-1] + diff) / fps <= 58.0:
        frames[-1] += diff
    for b, nf in zip(expanded, frames):
        b["seconds"] = round(nf / fps, 4)
        b["frames"] = nf
    chapters = []
    if fmt == "long":
        cur_s = 0.0
        for b in expanded:
            if b["chapter_title"]:
                chapters.append({"title": b["chapter_title"], "start_s": round(cur_s, 3)})
            cur_s += b["seconds"]
    return {
        "role": "Director",
        "topic": topic.strip(),
        "track": track,
        "format": fmt,
        "width": width,
        "height": height,
        "fps": fps,
        "lut": spec["lut"],
        "suite": spec["suite"],
        "platforms": platforms,
        "characters": spec["characters"],
        "beats": expanded,
        "chapters": chapters,
    }


def _hook_strategist(topic: str, track: TrackName, suite_name: str) -> dict[str, Any]:
    short = " ".join(topic.strip().split()[:6])
    axes = {
        "opening_text": [
            f"Why {short} shifts fast",
            f"Look closer at {short}",
            f"One detail behind {short}",
        ],
        "visual_angle": [
            f"Macro detail of {short}",
            f"Side cross-section of {short}",
        ],
        "motion_trigger": [
            "Immediate directional motion on frame 1",
            "Rapid focal pull across foreground texture",
        ],
    }
    matrix = hook_matrix(axes, load_suite(suite_name))
    # Strict 1-axis A/B hook pair for Brief.hooks (length == 2)
    return {
        "role": "Hook Strategist",
        "axes": axes,
        "matrix_count": len(matrix),
        "matrix_preview": matrix[:4],
        "ab_cards": (axes["opening_text"][0], axes["opening_text"][1]),
    }


def _screenwriter(topic: str, director: dict[str, Any], hooks: dict[str, Any], *, use_llm: bool = False) -> dict[str, Any]:
    short = " ".join(topic.strip().split()[:8])
    suite = load_suite(director["suite"])
    llm_route = ""
    drafted_beats: list[tuple[str, str]] | None = None
    if use_llm:
        try:
            from framecraft.backends.local_llm_router import LocalLLMRouter
            shots, llm_route = LocalLLMRouter().draft_shots(
                f"Track: {director['track']}. Topic: {short}. Concrete physical visuals and motion causes only.",
                len(director["beats"]),
            )
            drafted_beats = [(s.picture, s.cause) for s in shots]
        except Exception:
            drafted_beats = None

    lines = []
    for idx, b in enumerate(director["beats"]):
        if drafted_beats and idx < len(drafted_beats):
            pic, cause = drafted_beats[idx]
        else:
            role_txt = b["role"].replace("_", " ")
            pic = f"{role_txt.title()} view of {short} highlighting {b['subject'].replace('_', ' ')}"
            cause = f"Steady camera drift and natural physical motion across {b['subject'].replace('_', ' ')}"
        # Strip any accidental filler or compliance issues via lint_prompt
        if lint_prompt(pic, cause=cause)["fails"] or suite.errors(pic):
            pic = f"Clean documentary frame of {short} focusing on {b['subject'].replace('_', ' ')}"
            cause = f"Continuous physical movement across {b['subject'].replace('_', ' ')}"
        card = hooks["ab_cards"][0] if idx == 0 else b["role"].replace("_", " ").title()
        lines.append({"index": idx, "picture": pic, "cause": cause, "card": card})
    return {"role": "Screenwriter", "llm_route": llm_route or "offline_rules", "lines": lines}


def _shot_producer(director: dict[str, Any], hooks: dict[str, Any], script: dict[str, Any]) -> dict[str, Any]:
    beats = director["beats"]
    lines = script["lines"]
    chars = director["characters"]

    def make_brief_shot(idx: int, beat: dict[str, Any], line: dict[str, Any], card_text: str) -> dict[str, Any]:
        trans = beat["transition"]
        # Hooks open the film so they cannot use cross-shot transitions
        use_trans = trans != "cut" and idx > 0 and trans not in ("dissolve", "slide", "slide_cover", "luma_wipe", "match_zoom")
        shot: dict[str, Any] = {
            "picture": line["picture"],
            "cause": line["cause"],
            "seconds": beat["seconds"],
            "engine": "procedural",
            "card": card_text,
            "card_position": beat["card_position"],
            "params": {"effect": beat["effect"], "subject_tag": beat["subject"]},
        }
        if beat["characters"]:
            shot["characters"] = list(beat["characters"])
        if use_trans:
            shot["transition"] = {"kind": trans, "frames": min(6, max(2, beat["frames"] // 4))}
        return shot

    hook_a = make_brief_shot(0, beats[0], lines[0], hooks["ab_cards"][0])
    hook_b = make_brief_shot(0, beats[0], lines[0], hooks["ab_cards"][1])
    body = [make_brief_shot(i, b, l, l["card"]) for i, (b, l) in enumerate(zip(beats[1:], lines[1:]), 1)]

    slug = "".join(c if c.isalnum() else "-" for c in director["topic"].lower()).strip("-")[:24] or "studio"
    h8 = hashlib.sha256(f"{director['topic']}:{director['track']}:{director['format']}".encode()).hexdigest()[:6]
    brief_dict: dict[str, Any] = {
        "schema_version": 1,
        "id": f"{slug}-{h8}",
        "width": director["width"],
        "height": director["height"],
        "fps": director["fps"],
        "suite": director["suite"],
        "platforms": list(director["platforms"]),
        "look": {"lut": director["lut"], "grain": 0.6},
        "meta": {
            "title": director["topic"][:90],
            "description": f"{director['topic']} ({director['track']} {director['format']} plan; projections UNVERIFIED).",
            "tags": [director["track"].replace("_", ""), director["format"]],
            "made_with_ai": False,
        },
        "hooks": [hook_a, hook_b],
        "shots": body,
        "assets": [],
    }
    if chars:
        brief_dict["characters"] = chars
    if director["chapters"]:
        brief_dict["chapters"] = director["chapters"]

    validated = Brief.model_validate(brief_dict)
    # Multi-engine prompt packs per shot
    prompt_packs = []
    for s in (validated.hooks[0], *validated.shots):
        base = f"{s.picture}. Motion: {s.cause}."
        prompt_packs.append({
            "shot_id": s.id,
            "seconds": s.seconds,
            "engines": {
                "wan": f"{base} Consistent natural lighting, physically motivated movement.",
                "ltx": f"{base} Smooth continuous camera tracking, crisp motion.",
                "flux_keyframe": f"Opening still frame: {s.picture}. Balanced composition, clear subject separation.",
                "procedural": s.params,
                "threejs": {"scene_hint": s.params.get("subject_tag", s.id), "fps": validated.fps},
            },
        })
    return {"role": "Shot Producer", "brief": validated.model_dump(mode="json"), "prompt_packs": prompt_packs}


def ideate(
    topic: str,
    *,
    track: TrackName = "explainer_edu",
    fmt: FormatName = "short",
    seconds: float | None = None,
    fps: int = 24,
    use_llm: bool = False,
) -> dict[str, Any]:
    """Run the 4-role creative ideation pipeline and return brief, hook_axes, and storyboard_pack."""
    if not topic.strip():
        raise ValueError("topic cannot be empty")
    if track not in TRACK_SPECS:
        raise ValueError(f"unknown track {track!r}; choose {', '.join(TRACK_SPECS)}")
    if fmt not in ("short", "long"):
        raise ValueError("format must be 'short' or 'long'")
    dur = seconds if seconds is not None else (120.0 if fmt == "long" else 24.0)
    if dur < 8.0 or dur > 3600.0:
        raise ValueError("seconds must be between 8 and 3600")

    director = _director_plan(topic, track, fmt, dur, fps)
    hooks = _hook_strategist(topic, track, director["suite"])
    script = _screenwriter(topic, director, hooks, use_llm=use_llm)
    producer = _shot_producer(director, hooks, script)
    return {
        "topic": topic.strip(),
        "track": track,
        "format": fmt,
        "roles": ["Director", "Hook Strategist", "Screenwriter", "Shot Producer"],
        "director": {k: v for k, v in director.items() if k != "beats"},
        "hook_strategy": {k: v for k, v in hooks.items() if k != "axes"},
        "screenwriter": {"llm_route": script["llm_route"], "shot_count": len(script["lines"])},
        "brief": producer["brief"],
        "hook_axes": hooks["axes"],
        "prompt_packs": producer["prompt_packs"],
        "forecast": dict(FORECAST),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft ideate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="video subject or story premise")
    ap.add_argument("--track", choices=tuple(TRACK_SPECS), default="explainer_edu")
    ap.add_argument("--format", dest="fmt", choices=("short", "long"), default="short")
    ap.add_argument("--seconds", type=float, default=None, help="target runtime in seconds (default: 24 for short, 120 for long)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--use-llm", action="store_true", help="optionally draft shot descriptions via LocalLLMRouter")
    ap.add_argument("--out", type=Path, required=True, help="output folder for brief.json, hook_axes.json, storyboard_pack.json")
    a = ap.parse_args(argv)
    try:
        pack = ideate(a.topic, track=a.track, fmt=a.fmt, seconds=a.seconds, fps=a.fps, use_llm=a.use_llm)
        a.out.mkdir(parents=True, exist_ok=True)
        brief_path = a.out / "brief.json"
        atomic_write_json(brief_path, pack["brief"])
        atomic_write_json(a.out / "hook_axes.json", pack["hook_axes"])
        atomic_write_json(a.out / "storyboard_pack.json", {k: v for k, v in pack.items() if k != "brief"})
        lint_res = lint_brief(brief_path)
        preset = "documentary" if a.fmt == "long" or a.track == "long_doc" else "viral_short"
        rhythm_res = check_brief(brief_path, preset=preset, policy=PRESETS[preset].model_copy(update={"max_total_s": max(PRESETS[preset].max_total_s, (a.seconds or 120.0) + 5.0)}))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({
        "out": str(a.out),
        "track": pack["track"],
        "format": pack["format"],
        "hooks": len(pack["brief"]["hooks"]),
        "shots": len(pack["brief"]["shots"]),
        "hook_axes": list(pack["hook_axes"]),
        "lint_verdict": lint_res["verdict"],
        "rhythm_verdict": rhythm_res["verdict"],
        "forecast": FORECAST,
    }, ensure_ascii=False, indent=1))
    return 0 if lint_res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
