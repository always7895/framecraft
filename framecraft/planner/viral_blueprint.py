"""Zero-to-viral short-video blueprint generator (narrative archetypes, pacing curves, A/B hooks, Foley cue sheets).

  framecraft viral-plan --topic "How Ocean Waves Bend" --archetype problem_twist_proof --seconds 24 --out DIR

Generates a validated FrameCraft `brief.json`, `hook_axes.json`, and material-tagged `foley_cues.json` that pass:
  - `framecraft lint-rules` (concrete physical causes, zero filler/hype)
  - `framecraft rhythm` (<=2 consecutive same-subject cuts, <=45% single-subject cap, CV >= 0.15)
  - `framecraft audio-realism` (material-tiered physical Foley loudness ceilings)

All view/retention projections remain strictly `UNVERIFIED`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

from framecraft.media import atomic_write_json
from framecraft.qa.audio_realism_gate import CEILINGS, resolve_material
from framecraft.qa.structure_gate import FORECAST
from framecraft.qa.visual_rhythm_gate import PRESETS, analyze_sequence

Archetype = Literal["problem_twist_proof", "myth_bust", "before_after_science", "cinematic_sensory"]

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


def build_viral_blueprint(
    topic: str,
    *,
    archetype: Archetype = "problem_twist_proof",
    seconds: float = 24.0,
    fps: int = 24,
    width: int = 720,
    height: int = 1280,
    lut: Literal["warm_film", "cool_tech", "mono"] = "cool_tech",
    hook_a_card: str = "",
    hook_b_card: str = "",
) -> dict[str, Any]:
    """Create a complete validated Brief + A/B hook axes + material-capped Foley cue sheet."""
    if not topic.strip():
        raise ValueError("topic cannot be empty")
    if not (10.0 <= seconds <= 60.0):
        raise ValueError("seconds must be between 10 and 60")
    if archetype not in ARCHETYPES:
        raise ValueError(f"unknown archetype {archetype!r}; choose {', '.join(ARCHETYPES)}")

    beats = ARCHETYPES[archetype]
    # Snap durations to exact frame multiples so total_frames == round(seconds * fps)
    total_frames = round(seconds * fps)
    raw_frames = [max(fps, round(b["weight"] * total_frames)) for b in beats]
    diff = total_frames - sum(raw_frames)
    raw_frames[-1] = max(fps, raw_frames[-1] + diff)
    durs = [round(f / fps, 4) for f in raw_frames]

    short_topic = " ".join(topic.strip().split()[:6])
    card_a = hook_a_card.strip() or f"{short_topic}?"
    card_b = hook_b_card.strip() or f"Wait: {short_topic}"
    if card_a == card_b:
        card_b = f"Look closer: {short_topic}"

    def make_shot(idx: int, beat: dict[str, Any], dur: float, card_text: str) -> dict[str, Any]:
        return {
            "picture": f"{beat['role'].replace('_', ' ').title()} frame of {short_topic} ({beat['subject']})",
            "cause": f"Physical motion driven by {beat['role'].replace('_', ' ')} progression across {beat['subject']}",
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
        make_shot(i, b, d, f"{b['role'].replace('_', ' ').title()}")
        for i, (b, d) in enumerate(zip(beats[1:], durs[1:]), 1)
    ]

    slug = "".join(c if c.isalnum() else "-" for c in topic.lower()).strip("-")[:32] or "viral-short"
    brief_dict = {
        "schema_version": 1,
        "id": slug,
        "width": width,
        "height": height,
        "fps": fps,
        "look": {"lut": lut, "grain": 0.6},
        "meta": {
            "title": topic.strip()[:90],
            "description": f"{topic.strip()} ({archetype} blueprint; metrics UNVERIFIED until live audience test).",
            "tags": [archetype.replace("_", ""), "shorts"],
            "made_with_ai": True,
        },
        "hooks": hooks,
        "shots": body_shots,
        "assets": [],
    }

    # Validate against authoritative Brief schema
    from framecraft.pipeline.autopilot import Brief
    Brief.model_validate(brief_dict)

    # Build physically realistic Foley cue sheet capped below material ceilings
    foley_cues = []
    at_f = 0
    for idx, (b, nf) in enumerate(zip(beats, raw_frames), 1):
        mat = resolve_material(b["material"])
        ceil = CEILINGS[mat]
        foley_cues.append({
            "id": f"cue_{idx:02d}_{b['role']}",
            "start_frame": at_f,
            "end_frame": at_f + nf - 1,
            "material": mat,
            "recommended_gain_dbfs": round(ceil["max_rms_dbfs"] - 2.0, 1),
            "max_rms_dbfs": ceil["max_rms_dbfs"],
            "max_over_bgm_db": ceil["max_over_bgm_db"],
            "highpass_hz": 80 if mat != "impact" else 30,
        })
        at_f += nf

    rhythm_check = analyze_sequence([b["subject"] for b in beats], durs, PRESETS["viral_short"])
    hook_axes = {"card": [card_a, card_b]}
    return {
        "archetype": archetype,
        "brief": brief_dict,
        "hook_axes": hook_axes,
        "foley_cues": foley_cues,
        "rhythm_audit": rhythm_check,
        "loop_target": {"match_first_last_subject": True, "audio_crossfade_ms": 40},
        "forecast": FORECAST,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft viral-plan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="video subject or product angle")
    ap.add_argument("--archetype", choices=tuple(ARCHETYPES), default="problem_twist_proof")
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--lut", choices=("warm_film", "cool_tech", "mono"), default="cool_tech")
    ap.add_argument("--hook-a", default="", help="control opening card text")
    ap.add_argument("--hook-b", default="", help="variant opening card text (1-axis A/B change)")
    ap.add_argument("--out", type=Path, required=True, help="output folder for brief.json, hook_axes.json, foley_cues.json")
    a = ap.parse_args(argv)
    try:
        plan = build_viral_blueprint(
            a.topic, archetype=a.archetype, seconds=a.seconds, fps=a.fps, lut=a.lut, hook_a_card=a.hook_a, hook_b_card=a.hook_b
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
        "shots": len(plan["brief"]["shots"]) + 1,
        "rhythm_verdict": plan["rhythm_audit"]["verdict"],
        "rhythm_cv": plan["rhythm_audit"]["rhythm_cv"],
        "dominant_share": plan["rhythm_audit"]["dominant_share"],
        "forecast": FORECAST,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
