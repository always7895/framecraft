"""From a brief to an upload package in eight stages, with hard gates in between.

  framecraft autopilot --demo --out out/demo                  offline sample on the CPU: two playable 9:16 films, report, package
  framecraft autopilot --topic "How rivers bend" --out DIR    built-in storyboard, drawn on the CPU
  framecraft autopilot BRIEF.json --out DIR                   your storyboard; add --submit to allow cloud or GPU rendering

1 storyboard and two hook variants   2 schedule and budget   3 engine routing and shots   4 look: text, backings, transitions
5 sound master   6 picture, sound and retention gates   7 rules and red team   8 package, or publishing when approved

A shot that a cloud engine has to deliver stops the run with status WAITING and says which file is missing. Put it in place and run the
same command again; finished shots are kept. The last stage is a dry run (HOLD) unless --approve-publish is given and all gates pass.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from framecraft.backends.base import SAFE_ID, BackendError, JobSpec, StartEndFrameSpec, Strict
from framecraft.backends.flow import FlowPolicy
from framecraft.cli import BACKENDS, backend, ready
from framecraft.media import atomic_write_json, sha256_file, sha256_json
from framecraft.orchestration.cpm_dag import Task, critical_path, index, schedule, verify_schedule
from framecraft.post import audio_master
from framecraft.post.master_assembler import Card, Cut, Timeline, assemble
from framecraft.publish import Meta, publish_all
from framecraft.publish.platforms import pick
from framecraft.qa import declarative_eval, viral_retention_gate, visual_report, vqa_gate
from framecraft.schema.drama_bible import EpisodeSpec, SeriesBible, ShotSpec, check_series

DEMO = Path(__file__).with_name("demo_brief.json")
FREE = ("procedural", "threejs", "manim")  # run here on the CPU without asking
ENGINES = {"fx": ("procedural", "threejs", "manim"), "scene3d": ("blender_local", "colab"), "image": ("comfy_remote", "comfy_local"),
           "video": ("comfy_remote", "colab", "flow", "diffusers_local", "comfy_local")}
LANE = {"comfy_local": "local_gpu", "diffusers_local": "local_gpu", "blender_local": "local", "manim": "local", "procedural": "local"}
# Planning values in seconds for one shot, not measurements. Replace them with your own times through BriefShot.estimate_s.
ESTIMATE = {"procedural": 5, "threejs": 60, "manim": 45, "blender_local": 1800, "colab": 1200, "comfy_remote": 420, "comfy_local": 600, "diffusers_local": 900, "flow": 180}


class BriefShot(Strict):
    picture: str = Field(min_length=1)
    cause: str = Field(min_length=1)  # what drives the motion
    seconds: float = Field(gt=0, le=60)
    kind: Literal["fx", "scene3d", "video"] = "fx"
    engine: str = "auto"
    params: dict[str, Any] = {}     # parameters of the engine
    job: dict[str, Any] = {}        # other JobSpec fields, such as width, height, num_frames or negative_prompt
    start: Path | None = None       # keyframes, hashed on use
    end: Path | None = None
    source: Path | None = None      # a finished clip; nothing is rendered
    card: str = ""
    card_position: Literal["top", "center", "bottom"] = "bottom"
    card_style: Literal["box", "edge_band", "clean_shadow"] = "edge_band"
    card_motion: Literal["none", "rise"] = "rise"
    enter: Literal["cut", "punch", "dip"] = "cut"
    estimate_s: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _engine(self):
        if self.engine != "auto" and self.engine not in BACKENDS:
            raise ValueError(f"unknown engine {self.engine}; choose auto or one of {', '.join(BACKENDS)}")
        return self


class Brief(Strict):
    id: str = Field(pattern=SAFE_ID)
    meta: Meta
    width: int = Field(default=1080, ge=16, multiple_of=2)
    height: int = Field(default=1920, ge=16, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    seed: int = Field(default=1, ge=0, le=2**32 - 100)
    scene: str = "One continuous look: same light, same palette"
    hooks: tuple[BriefShot, ...] = Field(min_length=2, max_length=2)  # A and B: two ways to open the film
    shots: tuple[BriefShot, ...] = Field(min_length=1)
    audio: Path | None = None       # a finished mix; without it a placeholder score is synthesized
    suite: str = "general_creative"  # preset or YAML path
    budget_credits: int = Field(default=0, ge=0)
    platforms: tuple[str, ...] = ("all",)

    @model_validator(mode="after")
    def _hook_length(self):
        a, b = (round(h.seconds * self.fps) for h in self.hooks)
        if a != b:
            raise ValueError("both hooks need the same length, or the A/B test compares two things at once")
        pick(list(self.platforms))
        return self


def from_topic(topic: str, seed: int = 1) -> Brief:
    """A neutral four-shot storyboard around the topic. The wording is a starting point: edit brief.json before you publish."""
    base = json.loads(DEMO.read_text(encoding="utf-8"))
    base |= {"id": "topic-film", "seed": seed, "width": 1080, "height": 1920,
             "meta": {"title": topic, "description": f"{topic}. A short visual essay.", "tags": ["shorts", "motiongraphics"], "cover_s": 1.0}}
    base["hooks"][0]["card"], base["hooks"][1]["card"] = topic, f"{topic}?"
    for shot, card in zip(base["shots"], ("Look at the pattern", "Follow the movement", "Now see it again")):
        shot["card"] = card
    return Brief.model_validate(base)


def from_llm(topic: str) -> Brief:
    """Same frame, but a local model writes picture and cause of each shot. Nothing is sent to a cloud."""
    from framecraft.backends.local_llm_router import LocalLLMRouter
    brief = from_topic(topic)
    drafts, _ = LocalLLMRouter().draft_shots(topic, len(brief.shots))
    return brief.model_copy(update={"shots": tuple(s.model_copy(update={"picture": d.picture, "cause": d.cause}) for s, d in zip(brief.shots, drafts))})


class Autopilot:
    def __init__(self, brief: Brief, out, *, submit: bool = False, approve_publish: bool = False, variant: Literal["A", "B"] = "A"):
        self.b, self.out, self.submit, self.approve, self.variant = brief, Path(out), submit, approve_publish, variant
        self.shots = {"hook-a": brief.hooks[0], "hook-b": brief.hooks[1], **{f"shot-{i:02d}": s for i, s in enumerate(brief.shots, 2)}}
        self.frames = {k: max(1, round(s.seconds * brief.fps)) for k, s in self.shots.items()}
        self.body = [k for k in self.shots if not k.startswith("hook")]
        self.total = self.frames["hook-a"] + sum(self.frames[k] for k in self.body)
        self.suite = declarative_eval.load_suite(brief.suite)
        self.stages: list[dict] = []
        self.engine: dict[str, str] = {}
        self.jobs: dict[str, JobSpec] = {}
        self.twin: dict[str, str] = {}  # hook-b when it shows the same picture as hook-a: rendered and paid for once

    def order(self, variant: str) -> list[str]:
        return ["hook-a" if variant == "A" else "hook-b", *self.body]

    # ---------- 1 ----------
    def storyboard(self) -> dict:
        def episode(v):
            at, shots = 0, []
            for k in self.order(v):
                s = self.shots[k]
                shots.append(ShotSpec(id=k, first=at, last=at + self.frames[k] - 1, backend=self.engine[k], scene="main", picture=s.picture, cause=s.cause,
                                      card=s.card))
                at += self.frames[k]
            return EpisodeSpec(id=f"film-{v.lower()}", title=self.b.meta.title, description=self.b.meta.description, total_frames=at, shots=tuple(shots))

        self.series = SeriesBible(title=self.b.meta.title, fps=self.b.fps, scenes={"main": self.b.scene}, episodes=(episode("A"), episode("B")))
        atomic_write_json(self.out / "storyboard.json", self.series.model_dump(mode="json"))
        a, b = self.b.hooks
        changed = [k for k in ("picture", "card", "card_position", "card_style", "enter") if getattr(a, k) != getattr(b, k)]
        return {"status": "PASS", "shots": len(self.body) + 1, "frames": self.total, "hooks": {"A": a.card or a.picture, "B": b.card or b.picture}, "hook_differs_in": changed,
                "note": "" if len(changed) == 1 else "The hooks differ in more than one way, so a test shows which film wins, not why."}

    # ---------- 3a: routing comes before the schedule needs it ----------
    def route(self) -> None:
        """First engine of the list for this kind of shot that accepts the job and is not known to be missing here."""
        for n, (k, s) in enumerate(self.shots.items()):
            if s.source:
                self.engine[k] = "procedural" if s.engine == "auto" else s.engine
                continue
            frames = {"frames": StartEndFrameSpec.lock(s.start, s.end)} if s.start else {}
            count = self.frames[k] if s.kind != "video" else (self.frames[k] + 2) // 4 * 4 + 1  # video models want 4n+1
            self.jobs[k] = job = JobSpec(**{"id": k, "project": self.b.id, "kind": s.kind, "prompt": f"{s.picture}. Motion: {s.cause}. {self.b.scene}", "width": self.b.width,
                                            "height": self.b.height, "fps": self.b.fps, "num_frames": count, "seed": self.b.seed + max(0, n - 1),  # both hooks share one seed
                                             "params": s.params, **frames, **s.job})
            if k == "hook-b" and self.jobs.get("hook-a") == job.model_copy(update={"id": "hook-a"}):
                self.twin[k], self.engine[k] = "hook-a", self.engine["hook-a"]
                del self.jobs[k]
                continue
            tried = {}
            for name in ENGINES[s.kind] if s.engine == "auto" else (s.engine,):
                if s.engine == "auto" and ready(name) is False:
                    tried[name] = "not installed or not configured"
                    continue
                errors = backend(name, self.out / "clips").validate(job)
                if not errors:
                    self.engine[k] = name
                    break
                tried[name] = "; ".join(errors)
            else:
                raise BackendError(f"{k}: no engine can render this shot: {tried}")

    # ---------- 2 ----------
    def plan(self) -> dict:
        def lane(e):
            return LANE.get(e, e)

        tasks = [Task(id=k, lane=lane(e), duration_s=self.shots[k].estimate_s or ESTIMATE[e], project=k,
                      credits=FlowPolicy().cost(self.shots[k].kind) if e == "flow" else 0) for k, e in self.engine.items() if k in self.jobs]
        made = tuple(t.id for t in tasks)
        tasks += [Task(id="sound", lane="local", duration_s=5), Task(id="films", lane="local", duration_s=15, deps=(*made, "sound")),
                  Task(id="gates", lane="local", duration_s=20, deps=("films",)), Task(id="package", lane="local", duration_s=5, deps=("gates",))]
        dag = index(tasks)
        cost = sum(t.credits for t in tasks)
        if cost > self.b.budget_credits:
            return {"status": "FAIL", "detail": f"the plan costs {cost} Flow credits, the budget is {self.b.budget_credits}"}
        slots = schedule(dag, budget=self.b.budget_credits)
        if errors := verify_schedule(dag, slots, budget=self.b.budget_credits):
            return {"status": "FAIL", "detail": "; ".join(errors)}
        cpm = critical_path(dag)
        self.start = {s.id: s.start for s in slots}
        return {"status": "PASS", "credits": cost, "budget": self.b.budget_credits, "estimated_s": max(s.end for s in slots),
                "critical_path_s": cpm["makespan_s"], "critical_path": cpm["path"],
                "note": "Durations are planning values, not measurements."}

    # ---------- 3b ----------
    def clip(self, k: str) -> Path:
        k = self.twin.get(k, k)
        return self.shots[k].source or self.out / "clips" / f"{k}.mp4"

    def render(self) -> dict:
        clips = self.out / "clips"
        clips.mkdir(parents=True, exist_ok=True)
        waiting: dict[str, str] = {}
        todo = []
        for k, job in self.jobs.items():
            atomic_write_json(clips / f"{k}.job.json", {"engine": self.engine[k], "job": job.model_dump(mode="json")})
            mark, key = clips / f"{k}.done.json", sha256_json([self.engine[k], job.model_dump(mode="json")])
            old = json.loads(mark.read_text(encoding="utf-8")) if mark.is_file() else {}
            if self.clip(k).is_file() and (self.engine[k] not in FREE and not old or old.get("job") == key and old.get("clip") == sha256_file(self.clip(k))):
                continue  # rendered from this very job, or delivered by hand
            if self.engine[k] not in FREE and not self.submit:
                waiting[k] = f"{self.engine[k]}: run again with --submit, or put the finished clip at clips/{k}.mp4"
            else:
                todo.append((k, job, mark, key))

        def one(item):
            k, job, mark, key = item
            try:
                r = backend(self.engine[k], clips).submit(job)
            except (BackendError, OSError) as e:
                return k, f"{self.engine[k]}: {e}"
            if r.status != "succeeded":
                return k, f"{self.engine[k]}: {r.metadata.get('next', 'handed over')}; then put the clip at clips/{k}.mp4"
            if r.outputs[0].resolve() != self.clip(k).resolve():
                r.outputs[0].replace(self.clip(k))
            atomic_write_json(mark, {"job": key, "clip": sha256_file(self.clip(k))})
            return k, ""

        todo.sort(key=lambda x: self.start[x[0]])
        light = [x for x in todo if self.engine[x[0]] == "procedural"]
        with ThreadPoolExecutor(4) as pool:
            done = list(pool.map(one, light)) + [one(x) for x in todo if x not in light]
        waiting |= {k: why for k, why in done if why}
        return {"status": "WAITING" if waiting else "PASS", "engines": self.engine, "rendered": [k for k, why in done if not why], "waiting": waiting}

    # ---------- 4 ----------
    def timeline(self, variant: str, audio: Path | None) -> Timeline:
        at, cuts, cards = 0, [], []
        for k in self.order(variant):
            s, n = self.shots[k], self.frames[k]
            cuts.append(Cut(id=k, first=at, last=at + n - 1, source=self.clip(k), enter=s.enter))
            if s.card:
                inset = min(2, n // 8)
                cards.append(Card(text=s.card, first=at + inset, last=at + n - 1 - inset, position=s.card_position, backing=s.card_style,
                                  motion=s.card_motion, motion_frames=max(2, min(8, n // 4)), size=0.085 if k.startswith("hook") else 0.07))
            at += n
        return Timeline(width=self.b.width, height=self.b.height, fps=self.b.fps, total_frames=at, cuts=tuple(cuts), cards=tuple(cards), audio=audio)

    def look(self) -> dict:
        used = [self.shots[k] for k in self.shots]
        self.timeline("A", None), self.timeline("B", None)  # raises when a card does not fit its shot
        return {"status": "PASS", "backings": sorted({s.card_style for s in used if s.card}),
                "text_motion": sorted({s.card_motion for s in used if s.card}), "transitions": sorted({s.enter for s in used})}

    # ---------- 5 ----------
    def sound(self) -> dict:
        self.wav, mix = self.out / "master.wav", self.b.audio
        if not mix:
            starts, at = [], 0
            for k in self.order("A"):
                starts.append(at)
                at += self.frames[k]
            mix = audio_master.score(starts, self.total, self.b.fps, self.out / "score.wav", self.b.seed)
        return {"status": "PASS", "source": "your mix" if self.b.audio else "synthesized placeholder score", **audio_master.master(mix, self.wav)}

    # ---------- 6 ----------
    def gates(self) -> dict:
        limits = vqa_gate.Thresholds(width=self.b.width, height=self.b.height, fps=self.b.fps, total_frames=self.total)
        policy = viral_retention_gate.RetentionPolicy(max_static_s=self.suite.limits.max_static_s or 1.0, min_shots=min(3, len(self.body) + 1))

        def one(v):
            film, tl = self.out / f"film_{v}.mp4", self.timeline(v, self.wav)
            try:
                made = assemble(tl, film)
            except ValueError as e:
                return v, {"film": "", "fails": [str(e)]}
            atomic_write_json(self.out / f"film_{v}.timeline.json", tl.model_dump(mode="json"))
            with ThreadPoolExecutor(2) as both:
                first = both.submit(vqa_gate.run_gate, film, limits)
                kept, tech = viral_retention_gate.run_gate(film, policy, tl), first.result()
            visual_report.draw(film, tech, kept, self.out / f"report_{v}.png", title=f"{self.b.meta.title} [{v}]", limits=limits)
            return v, {"film": film.name, "sha256": made["sha256"], "cards": made["cards"], "technical": tech, "retention": kept,
                       "fails": [*tech["fails"], *kept["fails"]]}

        with ThreadPoolExecutor(2) as pool:
            films = dict(pool.map(one, "AB"))
        fails = [f"{v}: {x}" for v, r in films.items() for x in r["fails"]]
        return {"status": "FAIL" if fails else "PASS", "detail": "; ".join(fails), "films": films}

    # ---------- 7 ----------
    def rules(self) -> dict:
        found = [f.model_dump() for f in check_series(self.series, self.suite)]
        for name in pick(list(self.b.platforms)):
            m = self.b.meta.on(name)
            texts = {name: m.caption()} | {f"{name} {k}": m.model_copy(update=x.model_dump(exclude_none=True)).caption() for k, x in m.localizations.items()}
            found += [{"where": w, "rule": r, "detail": hit, "severity": "error"} for w, t in texts.items() for r, hit in self.suite.errors(t).items()]
        team = declarative_eval.run(self.suite)["counts"]
        errors = [f for f in found if f["severity"] == "error"]
        bad = [f"{f['where']}: {f['rule']} ({f['detail']})" for f in errors] + ([f"{team['FAIL']} red-team cases of the rule file fail"] if team["FAIL"] else [])
        return {"status": "FAIL" if bad else "PASS", "detail": "; ".join(bad), "suite": self.b.suite, "findings": found, "red_team": team,
                "note": "No match is not legal approval."}

    # ---------- 8 ----------
    def publish(self) -> dict:
        rows = publish_all(self.out / f"film_{self.variant}.mp4", self.b.meta, self.out / "publish", list(self.b.platforms), approve_publish=self.approve)
        states = {r.status for r in rows}
        status = "FAIL" if states & {"blocked", "failed", "unknown"} else "HOLD" if states <= {"dry_run", "package_only"} else "PASS"
        after = "See the reason of each platform in report.json." if self.approve else "Watch the film, then run again with --approve-publish."
        return {"status": status, "variant": self.variant, "platforms": [r.model_dump() for r in rows], "note": f"Nothing was sent. {after}" if status == "HOLD" else ""}

    def run(self) -> dict:
        """Stops at the first stage that does not pass, so a film that failed a gate is never packaged or sent."""
        self.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.out / "brief.json", self.b.model_dump(mode="json"))
        begin = time.monotonic()
        self.route()
        status = "PASS"
        for n, (name, fn) in enumerate((("storyboard", self.storyboard), ("schedule", self.plan), ("shots", self.render), ("look", self.look), ("sound", self.sound),
                                        ("quality gates", self.gates), ("rules", self.rules), ("publish", self.publish)), 1):
            at = time.monotonic()
            r = fn()
            self.stages.append({"stage": n, "name": name, **r, "took_s": round(time.monotonic() - at, 2)})
            status = r["status"]
            if status != "PASS":
                break
        report = {"brief": self.b.id, "status": status, "took_s": round(time.monotonic() - begin, 2), "stages": self.stages, "forecast": viral_retention_gate.FORECAST}
        atomic_write_json(self.out / "report.json", report)
        return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft autopilot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brief", nargs="?", type=Path)
    ap.add_argument("--demo", action="store_true", help="offline sample, no key, no GPU, no model")
    ap.add_argument("--topic", help="start from a few words instead of a brief")
    ap.add_argument("--llm", action="store_true", help="with --topic: a local model writes the shots")
    ap.add_argument("--out", type=Path, default=Path("out/autopilot"))
    ap.add_argument("--submit", action="store_true", help="allow engines that use a cloud account, credits or a GPU")
    ap.add_argument("--variant", choices=("A", "B"), default="A", help="the film that goes into the package")
    ap.add_argument("--approve-publish", action="store_true", help="send the film to every platform whose token is set")
    a = ap.parse_args(argv)
    if sum(map(bool, (a.brief, a.demo, a.topic))) != 1:
        ap.error("give a brief, --demo or --topic")
    if a.demo and a.approve_publish:
        ap.error("the demo film is a sample and is never published")
    try:
        brief = from_llm(a.topic) if a.topic and a.llm else from_topic(a.topic) if a.topic else Brief.model_validate_json((DEMO if a.demo else a.brief).read_bytes())
        r = Autopilot(brief, a.out, submit=a.submit, approve_publish=a.approve_publish, variant=a.variant).run()
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for s in r["stages"]:
        text = s.get("detail") or "; ".join(f"{k}: {v}" for k, v in s.get("waiting", {}).items()) or s.get("note", "")
        print(f"{s['stage']} {s['name']:<14}{s['status']:<8}{s['took_s']:>6.2f} s  {text}".rstrip())
    print(f"{r['status']} in {r['took_s']} s, see {a.out / 'report.json'}")
    return 0 if r["status"] in ("PASS", "HOLD") else 2 if r["status"] == "WAITING" else 1


if __name__ == "__main__":
    sys.exit(main())
