"""One brief per hook variant: the control against a film that differs in exactly one thing.

  framecraft hooks BRIEF.json --axes AXES.json --out DIR

AXES.json names fields of a shot, and the first value of each is the control: {"card": ["Look closer", "What is this?"], "enter": ["cut", "punch"]}.
Fields: card, card_position, card_style, card_motion, enter, camera, picture, cause, and params.NAME for a parameter of the engine, such as
params.effect. Every brief written holds hook A (control) and hook B (one change); run it with framecraft autopilot BRIEF --ab.
A variant is something to test with viewers, not a forecast.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from framecraft.media import atomic_write_json
from framecraft.pipeline.autopilot import Brief
from framecraft.qa.declarative_eval import load_suite
from framecraft.qa.structure_gate import hook_matrix

FIELDS = ("card", "card_position", "card_style", "card_motion", "enter", "camera", "picture", "cause")


def _with(hook: dict, axes: dict[str, str]) -> dict:
    hook = hook | {"params": dict(hook["params"])}
    for k, v in axes.items():
        if k.startswith("params."):
            hook["params"][k.removeprefix("params.")] = v
        else:
            hook[k] = v
    return hook


def variants(brief: Brief, axes: dict[str, list[str]]) -> list[dict]:
    """hook_matrix() rows after the control, each with its brief."""
    if bad := [k for k in axes if k not in FIELDS and not (k.startswith("params.") and k[7:])]:
        raise ValueError(f"unknown axes {bad}; choose from {', '.join(FIELDS)} and params.NAME")
    control = brief.hooks[0]
    if {"picture", "cause"} & set(axes) and (control.kind == "fx" or control.source or control.stock_query):
        raise ValueError("picture and cause do not change a drawn effect or a finished clip, so both films would be the same; vary params.NAME instead")
    if (control.transition and "enter" in axes) or (control.source or control.stock_query) and any(k.startswith("params.") for k in axes):
        raise ValueError("an axis has no effect on this hook: enter does not go with transition, and params does not go with a finished clip")
    data = brief.model_dump(mode="json")
    hook, names = data["hooks"][0], control.asset_ids()
    for part, name in (("source", "clip"), ("start", "start"), ("end", "end")):
        if hook[part]:
            hook[part]["asset_id"] = names[name]  # both hooks use the same file and its declared rights
    voices = (data.get("voiceover") or {}).get("segments", [])
    gone = {h["id"] for h in data["hooks"][1:]}
    kept = [v for v in voices if v["shot_id"] not in gone]
    other = next(iter(gone), next(x for x in ("hook-b", *(f"hook-b-{i}" for i in range(2, 1000))) if x not in {s.id for s in (*brief.hooks, *brief.shots)}))
    copies = []
    for v, s in zip(voices, brief.voiceover.segments if brief.voiceover else ()):
        if v["shot_id"] == control.id:  # the variant is spoken like the control
            if v["audio_path"]:
                v["audio_path"]["asset_id"] = s.asset_id
            copies.append(v | {"id": f"{v['id'][:62]}-b", "shot_id": other})
    out = []
    for row in hook_matrix(axes, load_suite(brief.suite))[1:]:
        base = {k: x[0] for k, x in axes.items()}
        new = data | {"id": f"{brief.id[:59]}-{row['id']}", "hooks": [_with(hook, base), _with(hook, row["axes"]) | {"id": other}], "assets": []}
        if voices:
            new["voiceover"] = data["voiceover"] | {"segments": [*kept, *copies]}
        made = Brief.model_validate(new)
        used = {made.audio_id, *(x for s in (*made.hooks, *made.shots) for x in s.asset_ids().values()), *(v.asset_id for v in (made.voiceover.segments if made.voiceover else ()))}
        made = Brief.model_validate(new | {"assets": [a for a in data["assets"] if a["asset_id"] in used]})
        out.append(row | {"brief": made})
    if not out:
        raise ValueError("no axis has a second value, so there is nothing to compare")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft hooks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brief", type=Path)
    ap.add_argument("--axes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    a = ap.parse_args(argv)
    try:
        axes = json.loads(a.axes.read_text(encoding="utf-8"))
        if not isinstance(axes, dict) or not all(isinstance(v, list) and all(isinstance(x, str) for x in v) for v in axes.values()):
            raise ValueError(f"{a.axes.name} has to be an object with a list of texts for every axis")
        rows = variants(Brief.model_validate_json(a.brief.read_bytes()), axes)
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError(f"{a.out} is not empty")
        a.out.mkdir(parents=True, exist_ok=True)
        table = []
        for row in rows:
            name = f"{row['id']}.brief.json"
            atomic_write_json(a.out / name, row["brief"].model_dump(mode="json"))
            table.append({k: v for k, v in row.items() if k != "brief"} | {"control": {k: x[0] for k, x in axes.items()}, "brief": name})
        atomic_write_json(a.out / "matrix.json", table)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(table, ensure_ascii=False, indent=1))
    return 1 if any(r["copy_errors"] for r in table) else 0


if __name__ == "__main__":
    sys.exit(main())
