"""framecraft: one entry point for every tool.

  framecraft backends                               list backends, what they render and whether they can run here
  framecraft lock START [END]                       print the "frames" object of a job, with hashes
  framecraft plan BACKEND JOB.json                  validate offline; prints workflow, spec or command
  framecraft submit BACKEND JOB.json --out DIR      render, or write the Colab bundle
  framecraft assemble TIMELINE.json --out FILM.mp4  frame-exact master with measured text contrast
      --voice VOICE.wav --words words.json          narration over the timeline's audio, and karaoke captions
      --caption-style bold_pop                      outlined captions whose spoken word pops up
  framecraft subtitles words.json --out DIR         .srt and .ass files
  framecraft autopilot BRIEF.json --out DIR         brief to publishing package, all gates; --demo runs offline
  framecraft autopilot --topic "SUBJECT" --out DIR  the same from a subject, planned by the language model you set up
  framecraft publish --video FILM.mp4 --platforms A,B --meta META.json   checks and package; sends only with --approve-publish
  framecraft hooks BRIEF.json --axes AXES.json --out DIR   one brief per hook variant, each against the same control
  framecraft hook-gate FILM.mp4 --timeline T.json   what the first 3 seconds show and say
  framecraft compose pip | split A B --out CLIP.mp4   two pictures in one, as a clip for a timeline
  framecraft clip FILM.mp4 --out DIR                the most promising parts of a long film, as files
  framecraft trim-silence FILM.mp4 --out DIR        cut the pauses out of picture, sound and words.json at once
  framecraft reframe FILM.mp4 --out VERTICAL.mp4    wide to 9:16, following one face
  framecraft beatsync MUSIC [--brief B --brief-out C]  find beats and move cuts onto them
  framecraft covers FILM.mp4 --out DIR              five cover suggestions to choose from
  framecraft analytics EXPORT.csv ... --out DIR     summary of platform exports, and A against B
  framecraft export TIMELINE.json --out DIR         cuts, separate sound tracks and subtitles for Premiere Pro, DaVinci Resolve, Final Cut Pro
  framecraft clean DIR                              list old run records, caches and leftovers; --apply deletes them
  framecraft voice install                          a Mandarin and English voice on this machine, no account; then: voice say "TEXT" --out V.wav
  framecraft transcribe FILM.mp4 --out DIR          words.json and .srt from a recording
  framecraft skills install --dest DIR              copy the manuals for AI agents to a folder; overwrites nothing
  framecraft viral-plan --topic "T" --out DIR       zero-to-viral blueprint (brief, A/B hooks, Foley cue sheet)
  framecraft sfx --kind K --out CUE.wav             procedural bandpass micro-SFX & seamless loop checker
  framecraft safezone --timeline T.json             5-platform 9:16 UI safe-zone occlusion gate
  framecraft audit-production PLAN.json             pre-spend rhythm, Foley realism, prompt & Flow/Colab CPM audit
  framecraft audio-realism --stem S.wav --material M  check physical Foley loudness, wrong proxies & 80Hz HPF
  framecraft rhythm VIDEO.mp4 | --brief BRIEF.json  anti-repetition monotony & scroll-stop pacing gate
  framecraft lint-rules [--prompt T] [--brief B]    enforceable prompt, cause & web_renderer determinism checks
  framecraft schema brief | timeline | job | words  print authoritative JSON Schema so agents never guess fields
  framecraft longform assemble|chapters|repurpose ...  16:9 multi-chapter long-form assembly & clip-first shorts repurpose
  framecraft ideate --topic "T" --out DIR           4-role creative studio (short/long, 6 tracks, A/B hooks, prompt packs)
  framecraft analyze-ref VIDEO.mp4                  local-only numeric reference structure blueprint (zero crawling/copying)
  framecraft benchmark VIDEO.mp4 [--timeline T.json] 12-gate track alignment & face-card occlusion check (UNVERIFIED forecast)
  framecraft calibrate --reports DIR --analytics A  fit channel structural targets from real exports (requires n >= 20)
  framecraft route [--kind video] [--no-local-gpu]  inspect engine routing and local GPU isolation lock
  framecraft screen IN.mp4 -o OUT.mp4               Tella-style audio-preserving screen composer (zoom, PiP, -14 LUFS)
  framecraft localize SRC --target-lang ja --out D  isochronous dubbing & subtitle localization (atempo clamped [0.85, 1.25])
  framecraft lip-sync VIDEO.mp4                     CPU mouth-activity vs speech-envelope sync check
  framecraft doctor [--json]                        find a broken install, missing tools and missing tokens
  framecraft studio --root DIR                      look at films and reports in the browser and run a brief again; this machine only, cannot publish
  framecraft mcp --root DIR                         six tools for AI agents over MCP; they prepare and check, and cannot publish
  framecraft --version
  framecraft fx | manim | diffusers | comfy-queue | llm | copy | vqa | structure ...   the tool's own options; add --help
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from framecraft import __version__

TOOLS = {"fx": "backends.threejs_fx", "manim": "backends.manim_fx", "diffusers": "backends.diffusers_local", "comfy-queue": "backends.comfy_local",
         "llm": "backends.local_llm_router", "copy": "qa.declarative_eval", "vqa": "qa.vqa_gate", "structure": "qa.structure_gate",
         "retention": "qa.viral_retention_gate", "doctor": "doctor", "publish": "publish.cli", "autopilot": "pipeline.autopilot",
         "subtitles": "post.subtitles", "mcp": "mcp_server", "clip": "clip.clipper", "reframe": "clip.reframe",
         "beatsync": "clip.beatsync", "covers": "post.cover_picker", "analytics": "analytics.ingest", "skills": "skills",
         "hooks": "planner.hooks", "hook-gate": "qa.hook_gate", "compose": "post.compose",
         "trim-silence": "clip.silence", "export": "export.bundle", "studio": "studio.server",
         "clean": "clean", "voice": "audio.voice_setup", "transcribe": "audio.transcribe",
         "audio-realism": "qa.audio_realism_gate", "rhythm": "qa.visual_rhythm_gate",
         "lint-rules": "qa.enforced_rules", "viral-plan": "planner.viral_blueprint",
         "sfx": "audio.sfx_synth", "safezone": "qa.safezone_gate",
         "audit-production": "qa.production_audit",
         "longform": "post.longform", "ideate": "crew.ideation",
         "screen": "post.screen_composer", "localize": "audio.localize",
         "lip-sync": "qa.lip_sync_gate"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if argv == ["--version"]:
        print(__version__)
        return 0
    prev_gpu_env = None
    prev_gpu_flag = None
    no_gpu_flag = "--no-local-gpu" in argv and (not argv or argv[0] != "route")
    if no_gpu_flag:
        from framecraft.backends.registry import local_gpu_disabled as _lgd
        from framecraft.backends.registry import set_disable_local_gpu as _set_lgd
        prev_gpu_env = os.environ.get("FRAMECRAFT_DISABLE_LOCAL_GPU")
        prev_gpu_flag = _lgd()
        os.environ["FRAMECRAFT_DISABLE_LOCAL_GPU"] = "1"
        _set_lgd(True)
        argv = [x for x in argv if x != "--no-local-gpu"]
    try:
        return _dispatch(argv)
    finally:
        if no_gpu_flag:
            from framecraft.backends.registry import set_disable_local_gpu as _set_lgd
            if prev_gpu_env is None:
                os.environ.pop("FRAMECRAFT_DISABLE_LOCAL_GPU", None)
            else:
                os.environ["FRAMECRAFT_DISABLE_LOCAL_GPU"] = prev_gpu_env
            _set_lgd(bool(prev_gpu_flag))


def _dispatch(argv: list[str]) -> int:
    if argv and argv[0] == "schema":
        from framecraft.qa.enforced_rules import main_schema
        return main_schema(argv[1:])
    if argv and argv[0] == "analyze-ref":
        from framecraft.qa.viral_benchmark import main_analyze_ref
        return main_analyze_ref(argv[1:])
    if argv and argv[0] == "benchmark":
        from framecraft.qa.viral_benchmark import main_benchmark
        return main_benchmark(argv[1:])
    if argv and argv[0] == "calibrate":
        from framecraft.qa.viral_benchmark import main_calibrate
        return main_calibrate(argv[1:])
    if argv and argv[0] in TOOLS:
        return importlib.import_module(f"framecraft.{TOOLS[argv[0]]}").main(argv[1:])
    # imported here, so that "framecraft doctor" still runs when OpenCV or another dependency is broken
    from framecraft import hardware, memory, plugins
    from framecraft.backends import fal_video
    from framecraft.backends.base import BackendError, JobSpec, StartEndFrameSpec
    from framecraft.backends.registry import BACKENDS, backend, local_gpu_disabled, ready, route_candidates
    plugins.load()
    ap = argparse.ArgumentParser(prog="framecraft", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    sub.add_parser("backends")
    p_route = sub.add_parser("route", help="show backend routing and local GPU isolation status")
    p_route.add_argument("--kind", choices=("video", "fx", "scene3d", "all"), default="all")
    p_route.add_argument("--no-local-gpu", action="store_true", help="skip all lane=='local_gpu' backends")
    p = sub.add_parser("lock")
    p.add_argument("start", type=Path)
    p.add_argument("end", type=Path, nargs="?")
    for cmd in ("plan", "submit"):
        p = sub.add_parser(cmd)
        p.add_argument("backend", choices=BACKENDS)
        p.add_argument("job", type=Path)
        p.add_argument("--out", type=Path, default=Path("out"))
        fal_video.add_options(p)
    p = sub.add_parser("assemble")
    p.add_argument("timeline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--voice", type=Path, help="narration, at most as long as the film; the audio of the timeline becomes the music under it")
    p.add_argument("--words", type=Path, help="words.json: burn karaoke captions into the bottom of the picture")
    p.add_argument("--caption-style", choices=("bold_pop",), help="look of the captions from --words")
    p.add_argument("--encoder", choices=(hardware.SOFTWARE, "auto"), default=hardware.SOFTWARE, help="auto: a hardware encoder that passes its test, else libx264")
    memory.add_option(p)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "backends":
            r = {k: {"runs": b.runs, "needs": b.needs, "lane": b.lane or k, "ready": ready(k)} for k, b in BACKENDS.items()}
        elif a.cmd == "route":
            locked = local_gpu_disabled() or a.no_local_gpu
            kinds = ("video", "fx", "scene3d") if a.kind == "all" else (a.kind,)
            r = {
                "local_gpu_locked": locked,
                "routes": {k: route_candidates(k, disable_local_gpu=locked) for k in kinds},
            }
        elif a.cmd == "lock":
            r = StartEndFrameSpec.lock(a.start, a.end).model_dump(mode="json")
        elif a.cmd == "assemble":
            from framecraft.post.master_assembler import Timeline, assemble, narrated
            memory.use(a.memory_profile)
            if a.caption_style and not a.words:
                raise ValueError("--caption-style needs --words")
            tl = Timeline.model_validate_json(a.timeline.read_bytes())
            tl, sound = narrated(tl, a.out, a.voice, a.words, a.caption_style and {"preset": a.caption_style}) if a.voice or a.words else (tl, {})
            r = assemble(tl, a.out, encoder=a.encoder) | sound
        else:
            r = getattr(backend(a.backend, a.out, fal_video.options(a)), a.cmd)(JobSpec.model_validate_json(a.job.read_bytes())).model_dump(mode="json")
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
