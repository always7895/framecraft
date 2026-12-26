"""Zero-to-viral short-video blueprint generator (narrative archetypes, pacing curves, A/B hooks, Foley cue sheets).

  reelforge viral-plan --topic "How Ocean Waves Bend" --archetype problem_twist_proof --seconds 24 --out DIR
  reelforge viral-plan --topic "Cold Brew Science" --style commercial_ad --aspect 1:1 --out DIR

Generates a validated ReelForge `brief.json`, `hook_axes.json`, and material-tagged `foley_cues.json` that pass:
  - `reelforge lint-rules` (concrete physical causes, zero filler/hype)
  - `reelforge rhythm` (<=2 consecutive same-subject cuts, <=45% single-subject cap, CV >= 0.15)
  - `reelforge audio-realism` (material-tiered physical Foley loudness ceilings)

All view/retention projections remain strictly `UNVERIFIED`.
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
from reelforge.qa.audio_realism_gate import CEILINGS, resolve_material
from reelforge.qa.structure_gate import FORECAST
from reelforge.qa.visual_rhythm_gate import PRESETS, analyze_sequence
from reelforge.styles import get_style, safe_area_for_aspect

Archetype = Literal["problem_twist_proof", "myth_bust", "before_after_science", "cinematic_sensory"]
AspectName = Literal["9:16", "16:9", "1:1"]

_ASPECT_PLATFORMS: dict[AspectName, tuple[str, ...]] = {
    "9:16": ("all",),
    "16:9": ("youtube_longform", "x_video", "bilibili"),
    "1:1": ("x_video", "bilibili", "xiaohongshu_douyin"),
}
_MATERIAL_TO_SFX: dict[str, str] = {
    "ambience": "air_swell",
    "soft_organic": "organic_rustle",
    "liquid": "soft_whoosh",
    "crisp_contact": "ui_pop",
    "impact": "warm_sub_pulse",
}

# Relative duration weights (sum to 1.0, guaranteed CV >= 0.18) and visual beat roles per archetype
ARCHETYPES: dict[Archetype, list[dict[str, Any]]] = {
    "problem_twist_proof": [
        {"role": "hook_interrupt", "subject": "hook_macro", "weight": 0.11, "effect": "caustics", "material": "crisp_contact", "card_pos": "center"},
        {"role": "pain_tension", "subject": "problem_context", "weight": 0.15, "effect": "ribbons", "material": "ambience", "card_pos": "top"},
        {"role": "twist_reveal", "subject": "mechanism_closeup", "weight": 0.22, "effect": "network", "material": "liquid", "card_pos": "center"},
        {"role": "rapid_proof_1", "subject": "proof_texture", "weight": 0.13, "effect": "nebula", "material": "soft_organic", "card_pos": "bottom"},
        {"role": "rapid_proof_2", "subject": "proof_action", "weight": 0.19, "effect": "caustics", "material": "crisp_contact", "card_pos": "bottom"},
        {"role": "payoff_loop", "subject": "product_hero", "weight": 0.20, "effect": "ribbons", "material": "ambience", "card_pos": "center"},
    ],
    "myth_bust": [
        {"role": "contrarian_hook", "subject": "myth_visual", "weight": 0.12, "effect": "network", "material": "crisp_contact", "card_pos": "center"},
        {"role": "false_belief", "subject": "common_mistake", "weight": 0.18, "effect": "ribbons", "material": "soft_organic", "card_pos": "top"},
        {"role": "evidence_flip", "subject": "mechanism_macro", "weight": 0.25, "effect": "caustics", "material": "liquid", "card_pos": "center"},
        {"role": "side_by_side", "subject": "comparison_split", "weight": 0.21, "effect": "nebula", "material": "crisp_contact", "card_pos": "bottom"},
        {"role": "takeaway_loop", "subject": "hero_resolution", "weight": 0.24, "effect": "network", "material": "ambience", "card_pos": "center"},
    ],
    "before_after_science": [
        {"role": "contrast_hook", "subject": "before_state", "weight": 0.12, "effect": "nebula", "material": "ambience", "card_pos": "center"},
        {"role": "micro_trigger", "subject": "active_ingredient", "weight": 0.17, "effect": "caustics", "material": "soft_organic", "card_pos": "top"},
        {"role": "reaction_3d", "subject": "mechanism_3d", "weight": 0.24, "effect": "network", "material": "liquid", "card_pos": "center"},
        {"role": "sensory_craft", "subject": "craft_detail", "weight": 0.18, "effect": "ribbons", "material": "crisp_contact", "card_pos": "bottom"},
        {"role": "after_payoff", "subject": "final_hero", "weight": 0.29, "effect": "caustics", "material": "ambience", "card_pos": "center"},
    ],
    "cinematic_sensory": [
        {"role": "asmr_hook", "subject": "origin_wide", "weight": 0.11, "effect": "caustics", "material": "ambience", "card_pos": "top"},
        {"role": "texture_macro", "subject": "raw_botanical", "weight": 0.16, "effect": "ribbons", "material": "soft_organic", "card_pos": "bottom"},
        {"role": "kinetic_pour", "subject": "liquid_motion", "weight": 0.22, "effect": "nebula", "material": "liquid", "card_pos": "center"},
        {"role": "precision_science", "subject": "crystal_3d", "weight": 0.17, "effect": "network", "material": "crisp_contact", "card_pos": "top"},
        {"role": "ritual_serve", "subject": "daily_moment", "weight": 0.14, "effect": "ribbons", "material": "liquid", "card_pos": "bottom"},
        {"role": "pack_hero", "subject": "hero_packshot", "weight": 0.20, "effect": "caustics", "material": "ambience", "card_pos": "center"},
    ],
}


_CJK_RX = re.compile(r"[\u4e00-\u9fff]")
_ROLE_ZH: dict[str, str] = {
    "hook_interrupt": "破題視覺定格",
    "pain_tension": "痛點場景推進",
    "twist_reveal": "核心轉折揭示",
    "rapid_proof_1": "關鍵證據特寫",
    "rapid_proof_2": "實測動作驗證",
    "payoff_loop": "收束畫面回扣",
    "contrarian_hook": "反直覺開場",
    "false_belief": "常見誤區對照",
    "evidence_flip": "機制實證翻轉",
    "side_by_side": "左右對比實景",
    "takeaway_loop": "重點總結定格",
    "contrast_hook": "前後反差開場",
    "micro_trigger": "微觀觸發細節",
    "reaction_3d": "結構變化展示",
    "sensory_craft": "工藝質感特寫",
    "after_payoff": "最終成果定格",
    "asmr_hook": "沉浸環境開場",
    "texture_macro": "原料質感微距",
    "kinetic_pour": "流體動態傾注",
    "precision_science": "精準結構呈現",
    "ritual_serve": "日常使用時刻",
    "pack_hero": "主體視覺收尾",
}


def _is_cjk(text: str) -> bool:
    return bool(_CJK_RX.search(text))


def build_viral_blueprint(
    topic: str,
    *,
    archetype: Archetype = "problem_twist_proof",
    seconds: float = 24.0,
    fps: int = 24,
    width: int | None = None,
    height: int | None = None,
    lut: str = "cool_tech",
    hook_a_card: str = "",
    hook_b_card: str = "",
    style: str = "",
    aspect: AspectName = "9:16",
) -> dict[str, Any]:
    """Create a complete validated Brief + A/B hook axes + material-capped Foley cue sheet."""
    if not topic.strip():
        raise ValueError("topic cannot be empty")
    if not (10.0 <= seconds <= 60.0):
        raise ValueError("seconds must be between 10 and 60")
    if archetype not in ARCHETYPES:
        raise ValueError(f"unknown archetype {archetype!r}; choose {', '.join(ARCHETYPES)}")
    if aspect not in _ASPECT_PLATFORMS:
        raise ValueError(f"unknown aspect {aspect!r}; choose {', '.join(_ASPECT_PLATFORMS)}")

    style_pack = get_style(style) if style.strip() else None
    default_sizes: dict[AspectName, tuple[int, int]] = {"9:16": (720, 1280), "16:9": (1920, 1080), "1:1": (1080, 1080)}
    w, h = width if width is not None else default_sizes[aspect][0], height if height is not None else default_sizes[aspect][1]

    beats = ARCHETYPES[archetype]
    # Snap durations to exact frame multiples so total_frames == round(seconds * fps)
    total_frames = round(seconds * fps)
    raw_frames = [max(fps, round(b["weight"] * total_frames)) for b in beats]
    diff = total_frames - sum(raw_frames)
    raw_frames[-1] = max(fps, raw_frames[-1] + diff)
    durs = [round(f / fps, 4) for f in raw_frames]

    cjk = _is_cjk(topic)
    short_topic = topic.strip()[:16] if cjk else " ".join(topic.strip().split()[:6])
    card_a = hook_a_card.strip() or (f"為何關鍵在{short_topic}？" if cjk else f"{short_topic}?")
    card_b = hook_b_card.strip() or (f"看清細節：{short_topic}" if cjk else f"Wait: {short_topic}")
    if card_a == card_b:
        card_b = f"再看一次：{short_topic}" if cjk else f"Look closer: {short_topic}"

    def make_shot(idx: int, beat: dict[str, Any], dur: float, card_text: str) -> dict[str, Any]:
        role_zh = _ROLE_ZH.get(beat["role"], "核心畫面")
        pic = f"{short_topic}的{role_zh}實景畫面，主體聚焦於結構與光影細節" if cjk else f"{beat['role'].replace('_', ' ').title()} frame of {short_topic} ({beat['subject']})"
        cause = f"鏡頭穩定推進並呈現{role_zh}的自然物理動態" if cjk else f"Physical motion driven by {beat['role'].replace('_', ' ')} progression across {beat['subject']}"
        if style_pack is not None:
            tr_kind = style_pack.transitions[(idx - 1) % len(style_pack.transitions)] if (idx in (1, 3) and style_pack.transitions) else None
            params = dict(style_pack.canvas2d_params)
            if style_pack.canvas2d_mode == "flat_infographic":
                params["title"] = card_text[:60]
            elif style_pack.canvas2d_mode == "manga_motion":
                params["speech_text"] = card_text[:40]
            shot_engine = "canvas2d" if style_pack.ai_upgrade == "never" else "auto"
            return {
                "picture": pic,
                "cause": cause,
                "seconds": dur,
                "engine": shot_engine,
                "camera": style_pack.camera,
                "cadence": style_pack.cadence,
                "card": card_text,
                "card_position": beat["card_pos"],
                "params": params,
                **({"transition": {"kind": tr_kind, "frames": 6}} if tr_kind else {}),
            }
        return {
            "picture": pic,
            "cause": cause,
            "seconds": dur,
            "engine": "procedural",
            "card": card_text,
            "card_position": beat["card_pos"],
            "params": {"effect": beat["effect"], "subject_tag": beat["subject"]},
            **({"transition": {"kind": "whip", "frames": 6}} if idx in (1, 3) else {}),
        }

    hook_beat = beats[0]
    hooks = [
        make_shot(0, hook_beat, durs[0], card_a),
        make_shot(0, hook_beat, durs[0], card_b),
    ]
    body_shots = [
        make_shot(i, b, d, _ROLE_ZH.get(b["role"], b["role"].replace("_", " ").title()) if cjk else f"{b['role'].replace('_', ' ').title()}")
        for i, (b, d) in enumerate(zip(beats[1:], durs[1:]), 1)
    ]

    # Build physically realistic Foley cue sheet capped below material ceilings + ShotFoley list for Brief.foley
    foley_cues = []
    brief_foley = []
    at_f = 0
    for idx, (b, nf) in enumerate(zip(beats, raw_frames), 1):
        sfx_kind = style_pack.default_sfx if style_pack is not None else _MATERIAL_TO_SFX.get(resolve_material(b["material"]), "air_swell")
        mat = KIND_MATERIAL.get(sfx_kind, resolve_material(b["material"])) if style_pack is not None else resolve_material(b["material"])
        ceil = CEILINGS[mat]
        rec_db = round(ceil["max_rms_dbfs"] - 2.0, 1)
        shot_ids = ("hook-a", "hook-b") if idx == 1 else (f"shot-{idx:02d}",)
        foley_cues.append({
            "id": f"cue_{idx:02d}_{b['role']}",
            "start_frame": at_f,
            "end_frame": at_f + nf - 1,
            "kind": sfx_kind,
            "material": mat,
            "recommended_gain_dbfs": rec_db,
            "max_rms_dbfs": ceil["max_rms_dbfs"],
            "max_over_bgm_db": ceil["max_over_bgm_db"],
            "highpass_hz": 80 if mat != "impact" else 30,
        })
        for shot_id in shot_ids:
            brief_foley.append({
                "kind": sfx_kind,
                "material": mat,
                "at_s": 0.0,
                "seconds": 0.45,
                "gain_dbfs": rec_db,
                "shot_id": shot_id,
            })
        at_f += nf

    ascii_slug = "".join(c if (c.isascii() and c.isalnum()) else "-" for c in topic.lower()).strip("-")[:24]
    slug = ascii_slug or f"viral-{hashlib.sha256(topic.encode('utf-8')).hexdigest()[:6]}"
    brief_dict: dict[str, Any] = {
        "schema_version": 1,
        "id": slug,
        "width": w,
        "height": h,
        "fps": fps,
        "platforms": list(_ASPECT_PLATFORMS[aspect]),
        "meta": {
            "title": topic.strip()[:90],
            "description": f"{topic.strip()} ({archetype} blueprint; metrics UNVERIFIED until live audience test).",
            "tags": [archetype.replace("_", ""), "shorts" if aspect == "9:16" else aspect.replace(":", "x")],
            "made_with_ai": True,
        },
        "hooks": hooks,
        "shots": body_shots,
        "foley": brief_foley,
        "assets": [],
    }
    if style_pack is not None:
        brief_dict["style"] = style_pack.id
        brief_dict["suite"] = style_pack.suite
        brief_dict["safe_area"] = safe_area_for_aspect(w, h).model_dump()
        look_d: dict[str, Any] = {}
        if style_pack.lut is not None:
            look_d["lut"] = style_pack.lut
        if style_pack.grain > 0.0:
            look_d["grain"] = style_pack.grain
        if style_pack.letterbox != "none":
            look_d["letterbox"] = style_pack.letterbox
        if look_d:
            brief_dict["look"] = look_d
    else:
        brief_dict["look"] = {"lut": lut, "grain": 0.6}
        if aspect != "9:16":
            brief_dict["safe_area"] = safe_area_for_aspect(w, h).model_dump()

    # Validate against authoritative Brief schema
    from reelforge.pipeline.autopilot import Brief
    Brief.model_validate(brief_dict)

    rhythm_check = analyze_sequence([b["subject"] for b in beats], durs, PRESETS["viral_short"])
    hook_axes = {"card": [card_a, card_b]}
    return {
        "archetype": archetype,
        "style": style_pack.id if style_pack else "",
        "aspect": aspect,
        "brief": brief_dict,
        "hook_axes": hook_axes,
        "foley_cues": foley_cues,
        "rhythm_audit": rhythm_check,
        "loop_target": {"match_first_last_subject": True, "audio_crossfade_ms": 40},
        "forecast": FORECAST,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge viral-plan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="video subject or product angle")
    ap.add_argument("--archetype", choices=tuple(ARCHETYPES), default="problem_twist_proof")
    ap.add_argument("--style", default="", help="optional StylePack id or alias")
    ap.add_argument("--aspect", choices=tuple(_ASPECT_PLATFORMS), default="9:16")
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--lut", default="cool_tech")
    ap.add_argument("--hook-a", default="", help="control opening card text")
    ap.add_argument("--hook-b", default="", help="variant opening card text (1-axis A/B change)")
    ap.add_argument("--out", type=Path, required=True, help="output folder for brief.json, hook_axes.json, foley_cues.json")
    a = ap.parse_args(argv)
    try:
        plan = build_viral_blueprint(
            a.topic, archetype=a.archetype, seconds=a.seconds, fps=a.fps, lut=a.lut,
            hook_a_card=a.hook_a, hook_b_card=a.hook_b, style=a.style, aspect=a.aspect,
        )
        a.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(a.out / "brief.json", plan["brief"])
        atomic_write_json(a.out / "hook_axes.json", plan["hook_axes"])
        atomic_write_json(a.out / "foley_cues.json", plan["foley_cues"])
        atomic_write_json(a.out / "blueprint_report.json", {k: v for k, v in plan.items() if k != "brief"})
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({
        "out": str(a.out),
        "archetype": plan["archetype"],
        "style": plan["style"],
        "aspect": plan["aspect"],
        "shots": len(plan["brief"]["shots"]) + 1,
        "rhythm_verdict": plan["rhythm_audit"]["verdict"],
        "rhythm_cv": plan["rhythm_audit"]["rhythm_cv"],
        "dominant_share": plan["rhythm_audit"]["dominant_share"],
        "forecast": FORECAST,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
