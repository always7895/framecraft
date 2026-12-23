"""framecraft: one entry point for every tool.

  framecraft backends                               list backends, what they render and whether they can run here
  framecraft lock START [END]                       print the "frames" object of a job, with hashes
  framecraft plan BACKEND JOB.json                  validate offline; prints workflow, spec or command
  framecraft submit BACKEND JOB.json --out DIR      render, or write the Colab bundle
  framecraft assemble TIMELINE.json --out FILM.mp4  frame-exact master with measured text contrast
  framecraft autopilot BRIEF.json --out DIR         brief to publishing package, all gates; --demo runs offline
  framecraft publish --video FILM.mp4 --platforms A,B --meta META.json   checks and package; sends only with --approve-publish
  framecraft fx | manim | diffusers | comfy-queue | llm | copy | vqa | retention ...   the tool's own options; add --help
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

from framecraft.backends.base import BackendError, JobSpec, StartEndFrameSpec

# name: module, class, where it runs, needs
BACKENDS = {
    "flow": ("flow", "FlowBackend", "cloud", "your own FlowTransport, from Python"),
    "colab": ("colab", "ColabBackend", "cloud", "a Google account"),
    "comfy_remote": ("comfy_remote", "ComfyRemoteBackend", "cloud", "FRAMECRAFT_COMFY_URL"),
    "comfy_local": ("comfy_local", "ComfyLocalBackend", "local", "a running ComfyUI"),
    "diffusers_local": ("diffusers_local", "DiffusersLocalBackend", "local", "torch and diffusers"),
    "blender_local": ("blender_local", "BlenderLocalBackend", "local", "Blender"),
    "threejs": ("threejs_fx", "ThreeJsBackend", "local CPU", "playwright and ffmpeg"),
    "manim": ("manim_fx", "ManimBackend", "local CPU", "manim"),
    "procedural": ("procedural", "ProceduralBackend", "local CPU", "nothing beyond ffmpeg"),
}
TOOLS = {"fx": "backends.threejs_fx", "manim": "backends.manim_fx", "diffusers": "backends.diffusers_local", "comfy-queue": "backends.comfy_local",
         "llm": "backends.local_llm_router", "copy": "qa.declarative_eval", "vqa": "qa.vqa_gate", "retention": "qa.viral_retention_gate",
         "publish": "publish.cli", "autopilot": "pipeline.autopilot"}


def ready(name: str) -> bool | None:
    """True or False when it can be checked without the network, else None."""
    module = {"threejs": "playwright", "manim": "manim", "diffusers_local": "diffusers"}.get(name)
    if module:
        return importlib.util.find_spec(module) is not None
    if name == "procedural":
        return shutil.which("ffmpeg") is not None or bool(os.environ.get("FRAMECRAFT_FFMPEG"))
    if name == "blender_local":
        return bool(os.environ.get("FRAMECRAFT_BLENDER") or shutil.which("blender"))
    return bool(os.environ.get("FRAMECRAFT_COMFY_URL")) if name == "comfy_remote" else None


def backend(name: str, out: Path):
    module, cls, *_ = BACKENDS[name]
    cls = getattr(importlib.import_module(f"framecraft.backends.{module}"), cls)
    if name == "flow":
        from framecraft.backends.flow import FlowGate
        return cls(FlowGate(out / "flow_state.json"))
    return cls(out)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if argv and argv[0] in TOOLS:
        return importlib.import_module(f"framecraft.{TOOLS[argv[0]]}").main(argv[1:])
    ap = argparse.ArgumentParser(prog="framecraft", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    sub.add_parser("backends")
    p = sub.add_parser("lock")
    p.add_argument("start", type=Path)
    p.add_argument("end", type=Path, nargs="?")
    for cmd in ("plan", "submit"):
        p = sub.add_parser(cmd)
        p.add_argument("backend", choices=BACKENDS)
        p.add_argument("job", type=Path)
        p.add_argument("--out", type=Path, default=Path("out"))
    p = sub.add_parser("assemble")
    p.add_argument("timeline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "backends":
            r = {k: {"runs": where, "needs": needs, "ready": ready(k)} for k, (_, _, where, needs) in BACKENDS.items()}
        elif a.cmd == "lock":
            r = StartEndFrameSpec.lock(a.start, a.end).model_dump(mode="json")
        elif a.cmd == "assemble":
            from framecraft.post.master_assembler import Timeline, assemble
            r = assemble(Timeline.model_validate_json(a.timeline.read_bytes()), a.out)
        else:
            r = getattr(backend(a.backend, a.out), a.cmd)(JobSpec.model_validate_json(a.job.read_bytes())).model_dump(mode="json")
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
