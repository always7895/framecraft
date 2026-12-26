"""Four-role multi-agent creative ideation pipeline (Director, Hook Strategist, Screenwriter, Shot Producer).

  reelforge ideate --topic "How Optical Fibers Trap Light" --track explainer_edu --format short --out DIR
  reelforge ideate --topic "How Bridges Survive Wind" --track long_doc --format long --seconds 120 --out DIR
  reelforge ideate --topic "Minimalist Desk Setup" --style stick_whiteboard --aspect 16:9 --out DIR

Runs offline via deterministic track templates and optionally enhances dialogue/visual beats via LocalLLMRouter
when `--use-llm` is passed. Outputs a validated `brief.json` (strictly 2 A/B hooks), a 3+ axis `hook_axes.json`
compatible with `structure_gate.hook_matrix()`, and a shot-by-shot multi-engine prompt pack (`storyboard_pack.json`).
All performance projections stay strictly `UNVERIFIED`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.media import atomic_write_json
from reelforge.pipeline.autopilot import Brief
from reelforge.qa.declarative_eval import load_suite
from reelforge.qa.enforced_rules import lint_brief, lint_prompt
from reelforge.qa.structure_gate import FORECAST, hook_matrix
from reelforge.qa.visual_rhythm_gate import PRESETS, check_brief
from reelforge.styles import StylePack, get_style, safe_area_for_aspect

FormatName = Literal["short", "long"]
AspectName = Literal["9:16", "16:9", "1:1"]
TrackName = Literal[
    "short_drama",
    "product_craft",
    "model_lifestyle",
    "explainer_edu",
    "unboxing_review",
    "long_doc",
]

ASPECT_SIZES: dict[AspectName, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}
ASPECT_PLATFORMS: dict[AspectName, tuple[str, ...]] = {
    "9:16": ("all",),
    "16:9": ("youtube_longform", "x_video", "bilibili"),
    "1:1": ("x_video", "bilibili", "xiaohongshu_douyin"),
}

_STICK_POSES = ("point_board", "talk", "think", "wave", "walk", "jump")
_MG_VARIANTS = ("title_split", "default", "gauge", "checklist", "packshot")
_ANIMATIC_MOVES = ("dolly_in", "pan_right", "tilt_up", "crane")
_KB_MOTIONS = ("push_in", "pan_lr", "pull_out", "parallax_depth", "specular_sweep")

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


def _canvas2d_params_for_beat(pack: StylePack, idx: int, card_text: str) -> dict[str, Any]:
    """Build valid Canvas2DSpec params varied cleanly per beat so shots stay visually distinct."""
    params = dict(pack.canvas2d_params)
    mode = pack.canvas2d_mode
    if mode == "stick_figure":
        params["pose"] = _STICK_POSES[idx % len(_STICK_POSES)]
    elif mode == "flat_infographic":
        if params.get("variant") == "storyboard_animatic":
            params["camera_move"] = _ANIMATIC_MOVES[idx % len(_ANIMATIC_MOVES)]
            params["title"] = card_text[:60]
        else:
            params["variant"] = _MG_VARIANTS[idx % len(_MG_VARIANTS)]
            params["title"] = card_text[:60]
    elif mode == "ken_burns_25d" and idx > 0:
        if params.get("motion") not in ("specular_sweep", "parallax_depth"):
            params["motion"] = _KB_MOTIONS[idx % len(_KB_MOTIONS)]
    elif mode == "manga_motion":
        params["speech_text"] = card_text[:40]
        params["speedlines"] = "radial" if idx % 2 == 0 else "diagonal"
    return params


def _director_plan(
    topic: str,
    track: TrackName,
    fmt: FormatName,
    seconds: float,
    fps: int,
    *,
    style_pack: StylePack | None = None,
    aspect: AspectName | None = None,
) -> dict[str, Any]:
    spec = TRACK_SPECS[track]
    resolved_aspect: AspectName = aspect if aspect is not None else ("16:9" if fmt == "long" else "9:16")
    width, height = ASPECT_SIZES[resolved_aspect]
    if style_pack is not None or aspect is not None:
        platforms = ASPECT_PLATFORMS[resolved_aspect]
    else:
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
        "aspect": resolved_aspect,
        "width": width,
        "height": height,
        "fps": fps,
        "lut": style_pack.lut if style_pack is not None else spec["lut"],
        "suite": style_pack.suite if style_pack is not None else spec["suite"],
        "platforms": platforms,
        "characters": spec["characters"],
        "beats": expanded,
        "chapters": chapters,
    }


_CJK_RX = re.compile(r"[\u4e00-\u9fff]")


def _is_cjk(text: str) -> bool:
    return bool(_CJK_RX.search(text))


def _hook_strategist(topic: str, track: TrackName, suite_name: str) -> dict[str, Any]:
    cjk = _is_cjk(topic)
    short = topic.strip()[:16] if cjk else " ".join(topic.strip().split()[:6])
    if cjk:
        axes = {
            "opening_text": [
                f"為何關鍵在{short}",
                f"看清細節：{short}",
                f"{short}背後的核心機制",
            ],
            "visual_angle": [
                f"{short}微距結構特寫",
                f"{short}剖面動態視角",
            ],
            "motion_trigger": [
                "首幀即刻推進物理動態",
                "焦點快速切換前景材質紋理",
            ],
        }
    else:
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
    cjk = _is_cjk(topic)
    short = topic.strip()[:18] if cjk else " ".join(topic.strip().split()[:8])
    suite = load_suite(director["suite"])
    llm_route = ""
    drafted_beats: list[tuple[str, str]] | None = None
    if use_llm:
        try:
            from reelforge.backends.local_llm_router import LocalLLMRouter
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
        elif cjk:
            pic = f"{short}的實景分鏡畫面，清晰呈現主體結構與光影層次"
            cause = f"鏡頭穩定推進並帶動{short}的自然物理運動"
        else:
            role_txt = b["role"].replace("_", " ")
            pic = f"{role_txt.title()} view of {short} highlighting {b['subject'].replace('_', ' ')}"
            cause = f"Steady camera drift and natural physical motion across {b['subject'].replace('_', ' ')}"
        # Strip any accidental filler or compliance issues via lint_prompt
        if lint_prompt(pic, cause=cause)["fails"] or suite.errors(pic):
            if cjk:
                pic = f"{short}的清晰實景鏡頭，聚焦主體物理細節"
                cause = f"畫面呈現{short}連續自然位移與光影變化"
            else:
                pic = f"Clean documentary frame of {short} focusing on {b['subject'].replace('_', ' ')}"
                cause = f"Continuous physical movement across {b['subject'].replace('_', ' ')}"
        card = hooks["ab_cards"][0] if idx == 0 else (f"步驟 {idx + 1}：{short[:8]}" if cjk else b["role"].replace("_", " ").title())
        lines.append({"index": idx, "picture": pic, "cause": cause, "card": card})
    return {"role": "Screenwriter", "llm_route": llm_route or "offline_rules", "lines": lines}


def _shot_producer(
    director: dict[str, Any],
    hooks: dict[str, Any],
    script: dict[str, Any],
    *,
    style_pack: StylePack | None = None,
) -> dict[str, Any]:
    beats = director["beats"]
    lines = script["lines"]
    chars = director["characters"]

    def make_brief_shot(idx: int, beat: dict[str, Any], line: dict[str, Any], card_text: str) -> dict[str, Any]:
        trans = style_pack.transitions[(idx - 1) % len(style_pack.transitions)] if (style_pack and idx > 0 and style_pack.transitions) else beat["transition"]
        # Hooks (idx == 0) open the film so they cannot use cross-shot transitions; body shots (idx > 0) preserve all valid transitions
        use_trans = trans != "cut" and idx > 0
        if style_pack is not None:
            shot_engine = "canvas2d" if style_pack.ai_upgrade == "never" else "auto"
            shot: dict[str, Any] = {
                "picture": line["picture"],
                "cause": line["cause"],
                "seconds": beat["seconds"],
                "engine": shot_engine,
                "camera": style_pack.camera,
                "cadence": style_pack.cadence,
                "card": card_text,
                "card_position": beat["card_position"],
                "params": _canvas2d_params_for_beat(style_pack, idx, card_text),
            }
        else:
            shot = {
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

    slug = "".join(c if (c.isascii() and c.isalnum()) else "-" for c in director["topic"].lower()).strip("-")[:24] or "studio"
    seed_key = f"{director['topic']}:{director['track']}:{director['format']}:{style_pack.id if style_pack else ''}:{director['aspect']}"
    h8 = hashlib.sha256(seed_key.encode()).hexdigest()[:6]
    brief_dict: dict[str, Any] = {
        "schema_version": 1,
        "id": f"{slug}-{h8}",
        "width": director["width"],
        "height": director["height"],
        "fps": director["fps"],
        "suite": director["suite"],
        "platforms": list(director["platforms"]),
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
    if style_pack is not None:
        brief_dict["style"] = style_pack.id
        brief_dict["safe_area"] = safe_area_for_aspect(director["width"], director["height"]).model_dump()
        look_dict: dict[str, Any] = {}
        if style_pack.lut is not None:
            look_dict["lut"] = style_pack.lut
        if style_pack.grain > 0.0:
            look_dict["grain"] = style_pack.grain
        if style_pack.letterbox != "none":
            look_dict["letterbox"] = style_pack.letterbox
        if look_dict:
            brief_dict["look"] = look_dict
        # Wire style-matched ShotFoley cues on cut boundaries (at_s=0.0 relative to shot start; cover both A/B hooks)
        foley_list: list[dict[str, Any]] = []
        sfx_kind = style_pack.default_sfx
        mat = KIND_MATERIAL.get(sfx_kind, "ambience")
        for idx, _b in enumerate(beats):
            shot_ids = ("hook-a", "hook-b") if idx == 0 else (f"shot-{idx + 1:02d}",)
            for shot_id in shot_ids:
                foley_list.append({
                    "kind": sfx_kind,
                    "material": mat,
                    "at_s": 0.0,
                    "seconds": 0.45,
                    "shot_id": shot_id,
                })
        brief_dict["foley"] = foley_list
    else:
        brief_dict["look"] = {"lut": director["lut"], "grain": 0.6}
    if chars:
        brief_dict["characters"] = chars
    if director["chapters"]:
        brief_dict["chapters"] = director["chapters"]

    validated = Brief.model_validate(brief_dict)
    # Multi-engine prompt packs per shot
    prefix = f"{style_pack.prompt_style_prefix}. " if style_pack else ""
    prompt_packs = []
    for idx, s in enumerate((validated.hooks[0], *validated.shots)):
        base = f"{prefix}{s.picture}. Motion: {s.cause}."
        subj_tag = beats[idx]["subject"] if idx < len(beats) else s.id
        prompt_packs.append({
            "shot_id": s.id,
            "seconds": s.seconds,
            "subject_tag": subj_tag,
            "engines": {
                "wan": f"{base} Consistent natural lighting, physically motivated movement.",
                "ltx": f"{base} Smooth continuous camera tracking, crisp motion.",
                "flux_keyframe": f"Opening still frame: {prefix}{s.picture}. Balanced composition, clear subject separation.",
                "procedural": s.params if s.engine == "procedural" else {"effect": beats[idx]["effect"] if idx < len(beats) else "nebula"},
                "canvas2d": s.params if s.engine == "canvas2d" else (style_pack.canvas2d_params if style_pack else {"mode": "flat_infographic"}),
                "threejs": {"scene_hint": subj_tag, "fps": validated.fps},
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
    style: str = "",
    aspect: AspectName | None = None,
) -> dict[str, Any]:
    """Run the 4-role creative ideation pipeline and return brief, hook_axes, and storyboard_pack."""
    if not topic.strip():
        raise ValueError("topic cannot be empty")
    if track not in TRACK_SPECS:
        raise ValueError(f"unknown track {track!r}; choose {', '.join(TRACK_SPECS)}")
    if fmt not in ("short", "long"):
        raise ValueError("format must be 'short' or 'long'")
    if aspect is not None and aspect not in ASPECT_SIZES:
        raise ValueError(f"unknown aspect {aspect!r}; choose {', '.join(ASPECT_SIZES)}")
    style_pack = get_style(style) if style.strip() else None
    dur = seconds if seconds is not None else (120.0 if fmt == "long" else 24.0)
    if dur < 8.0 or dur > 3600.0:
        raise ValueError("seconds must be between 8 and 3600")

    director = _director_plan(topic, track, fmt, dur, fps, style_pack=style_pack, aspect=aspect)
    hooks = _hook_strategist(topic, track, director["suite"])
    script = _screenwriter(topic, director, hooks, use_llm=use_llm)
    producer = _shot_producer(director, hooks, script, style_pack=style_pack)
    return {
        "topic": topic.strip(),
        "track": track,
        "format": fmt,
        "style": style_pack.id if style_pack else "",
        "aspect": director["aspect"],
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
    ap = argparse.ArgumentParser(prog="reelforge ideate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="video subject or story premise")
    ap.add_argument("--track", choices=tuple(TRACK_SPECS), default="explainer_edu")
    ap.add_argument("--format", dest="fmt", choices=("short", "long"), default="short")
    ap.add_argument("--style", default="", help="optional StylePack id or alias (e.g. blockbuster, stick_whiteboard, anime_cel)")
    ap.add_argument("--aspect", choices=tuple(ASPECT_SIZES), default=None, help="override aspect ratio (9:16, 16:9, 1:1)")
    ap.add_argument("--seconds", type=float, default=None, help="target runtime in seconds (default: 24 for short, 120 for long)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--use-llm", action="store_true", help="optionally draft shot descriptions via LocalLLMRouter")
    ap.add_argument("--out", type=Path, required=True, help="output folder for brief.json, hook_axes.json, storyboard_pack.json")
    a = ap.parse_args(argv)
    try:
        pack = ideate(a.topic, track=a.track, fmt=a.fmt, seconds=a.seconds, fps=a.fps, use_llm=a.use_llm, style=a.style, aspect=a.aspect)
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
        "style": pack["style"],
        "aspect": pack["aspect"],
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
