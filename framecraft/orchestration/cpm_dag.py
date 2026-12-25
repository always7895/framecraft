"""Critical-path scheduling over several clouds: lane capacity, Flow pacing and a credit budget.

A list scheduler ordered by longest remaining path. It is a heuristic; critical_path() gives the lower bound to compare with.
Every schedule can be checked by verify_schedule(), which shares no code with the scheduler except the Flow pacing constants.
"""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from graphlib import TopologicalSorter

from pydantic import Field, field_validator

from framecraft.backends.base import Strict
from framecraft.backends.flow import FlowPolicy, next_slot
from framecraft.backends.registry import BACKENDS

EPS = 1e-6
DEFAULT_CAPACITY = {"flow": 4, "colab": 1, "comfy_remote": 1, "threejs": 2, "local": 4, "local_gpu": 1}


def capacities(changes: Mapping[str, int] | None = None) -> dict[str, int]:
    """Jobs at a time for every lane. A backend that is new in the registry gets a lane of its own."""
    return {**{b.lane or name: 1 for name, b in BACKENDS.items()}, **DEFAULT_CAPACITY, **(changes or {})}


class Task(Strict):
    id: str
    lane: str  # local = CPU work: Manim, assembly, QA. local_gpu = one job at a time
    duration_s: float = Field(ge=0, allow_inf_nan=False)
    deps: tuple[str, ...] = ()
    project: str = ""
    credits: int = Field(default=0, ge=0)
    not_before: float = Field(default=0, ge=0, allow_inf_nan=False)

    @field_validator("lane")
    @classmethod
    def _lane(cls, v):
        if v not in capacities():
            raise ValueError(f"unknown lane {v}; choose {', '.join(capacities())}")
        return v


class Slot(Strict):
    id: str
    start: float
    end: float


def index(tasks: Iterable[Task]) -> dict[str, Task]:
    """Reject duplicate ids, missing dependencies, cycles, and credits on lanes that do not use them."""
    tasks = list(tasks)
    dag = {t.id: t for t in tasks}
    if len(dag) != len(tasks):
        raise ValueError("duplicate task id")
    for t in tasks:
        if missing := set(t.deps) - dag.keys():
            raise ValueError(f"{t.id} depends on missing {sorted(missing)}")
        if t.credits and t.lane != "flow":
            raise ValueError(f"{t.id}: only flow tasks cost credits")
    list(TopologicalSorter({t.id: t.deps for t in tasks}).static_order())  # raises CycleError
    return dag


def tails(dag: Mapping[str, Task]) -> dict[str, float]:
    """Longest path from the start of each task to the end of the graph."""
    order = list(TopologicalSorter({k: t.deps for k, t in dag.items()}).static_order())
    out = {k: t.duration_s for k, t in dag.items()}
    for k in reversed(order):
        for d in dag[k].deps:
            out[d] = max(out[d], dag[d].duration_s + out[k])
    return out


def critical_path(dag: Mapping[str, Task]) -> dict:
    """Classic CPM with unlimited lanes: a lower bound for any real schedule."""
    order = list(TopologicalSorter({k: t.deps for k, t in dag.items()}).static_order())
    start: dict[str, float] = {}
    for k in order:
        start[k] = max([dag[k].not_before, *(start[d] + dag[d].duration_s for d in dag[k].deps)])
    tail = tails(dag)
    total = max((start[k] + tail[k] for k in dag), default=0.0)
    slack = {k: total - start[k] - tail[k] for k in order}
    path = []
    at = next((k for k in order if slack[k] < EPS and not dag[k].deps), None) or next((k for k in order if slack[k] < EPS), None)
    while at:
        path.append(at)
        end = start[at] + dag[at].duration_s
        at = next((k for k in order if at in dag[k].deps and slack[k] < EPS and abs(start[k] - end) < EPS), None)
    return {"makespan_s": total, "path": path, "slack": slack}


def select_projects(dag: Mapping[str, Task], budget: int, value: Mapping[str, float] | None = None) -> list[str]:
    """Exact 0/1 knapsack: which projects to fund. Default value 1 each, so it funds the most projects, then spends the least.
    Projects are treated as independent; tasks without a project are always kept and must be free."""
    if budget < 0:
        raise ValueError("budget is negative")
    if any(t.credits and not t.project for t in dag.values()):
        raise ValueError("a task with credits needs a project")
    cost: dict[str, int] = {}
    for t in dag.values():
        if t.project:
            cost[t.project] = cost.get(t.project, 0) + t.credits
    best: dict[int, tuple[float, tuple[str, ...]]] = {0: (0.0, ())}
    for p, c in cost.items():
        for spent, (v, picked) in sorted(best.items(), reverse=True):
            s, nv = spent + c, v + (value or {}).get(p, 1)
            if s <= budget and nv > best.get(s, (-math.inf,))[0]:
                best[s] = (nv, (*picked, p))
    return list(max(best.items(), key=lambda kv: (kv[1][0], -kv[0]))[1][1])


def fund(dag: Mapping[str, Task], projects: Iterable[str]) -> dict[str, Task]:
    """Keep the chosen projects and shared tasks. A kept task may not depend on a dropped one."""
    keep = set(projects) | {""}
    return index(t for t in dag.values() if t.project in keep)


def schedule(dag: Mapping[str, Task], *, capacity: Mapping[str, int] | None = None, policy: FlowPolicy | None = None,
             budget: int | None = None) -> list[Slot]:
    """Start times from t=0. Zero-credit Flow edits fill the cooldown but never push back a paid send that is ready."""
    cap, policy = capacities(capacity), policy or FlowPolicy()
    if any(cap[t.lane] < 1 for t in dag.values()):
        raise ValueError("lane capacity must be at least 1")
    need = sum(t.credits for t in dag.values())
    if budget is not None and need > budget:
        raise ValueError(f"tasks cost {need}, budget is {budget}; use select_projects() first")
    tail = tails(dag)
    waiting = sorted(dag, key=lambda k: (-tail[k], k))
    pos_durs = [x.duration_s for x in dag.values() if x.duration_s > 0]
    eps = min(EPS, min(pos_durs) / 4) if pos_durs else EPS
    slots: dict[str, Slot] = {}
    sends: list[tuple[float, bool]] = []
    t = 0.0
    while waiting:
        def ready_at(k: str) -> float:
            deps = dag[k].deps
            return max([dag[k].not_before, *(slots[d].end for d in deps)]) if all(d in slots for d in deps) else math.inf

        running = [slots[k] for k in slots if slots[k].end > t + eps]
        ready = [k for k in waiting if ready_at(k) <= t + eps]
        busy_flow_projects = {dag[s.id].project for s in running if dag[s.id].lane == "flow" and dag[s.id].project}
        paid_ready = any(
            dag[k].credits and (not dag[k].project or dag[k].project not in busy_flow_projects)
            for k in ready
        )
        started, wake = None, []
        for k in ready:
            x = dag[k]
            if sum(dag[s.id].lane == x.lane for s in running) >= cap[x.lane]:
                continue
            if x.lane == "flow":
                if x.project and x.project in busy_flow_projects:
                    continue
                at = next_slot(policy, sends, x.credits > 0, t)
                if at > t + eps:
                    wake.append(at)
                    continue
                if not x.credits and paid_ready:
                    paid_at = next_slot(policy, sends, True, t)
                    if t + policy.global_gap_s > paid_at + eps:
                        wake.append(paid_at)
                        continue
                sends.append((t, x.credits > 0))
            started = k
            break
        if started:
            slots[started] = Slot(id=started, start=t, end=t + dag[started].duration_s)
            waiting.remove(started)
            continue
        later = [*wake, *(s.end for s in running), *(r for k in waiting if t + eps < (r := ready_at(k)) < math.inf)]
        t = min(x for x in later if x > t + eps / 2)
    return sorted(slots.values(), key=lambda s: (s.start, s.id))


def verify_schedule(dag: Mapping[str, Task], slots: Iterable[Slot], *, capacity: Mapping[str, int] | None = None,
                    policy: FlowPolicy | None = None, budget: int | None = None) -> list[str]:
    cap, policy = capacities(capacity), policy or FlowPolicy()
    slots = sorted(slots, key=lambda s: s.start)
    by, out = {s.id: s for s in slots}, []
    if len(slots) != len(by) or by.keys() != dag.keys():
        return ["schedule and graph do not hold the same tasks"]
    pos_durs = [x.duration_s for x in dag.values() if x.duration_s > 0]
    eps = min(EPS, min(pos_durs) / 4) if pos_durs else EPS
    for s in slots:
        x = dag[s.id]
        if not (math.isfinite(s.start) and math.isfinite(s.end)) or abs(s.end - s.start - x.duration_s) > 1e-3 or s.start < x.not_before - eps:
            out.append(f"{s.id} has a wrong duration or starts too early")
        out += [f"{s.id} starts before {d} ends" for d in x.deps if by[d].end > s.start + eps]
        same = [o for o in slots if o.start <= s.start + eps and o.end > s.start + eps and dag[o.id].lane == x.lane]
        if len(same) > cap[x.lane]:
            out.append(f"{x.lane} runs {len(same)} tasks at {s.start:.0f}")
        if x.lane == "flow" and x.project and sum(dag[o.id].project == x.project for o in same) > 1:
            out.append(f"project {x.project} has two Flow jobs at {s.start:.0f}")
    flow = [s for s in slots if dag[s.id].lane == "flow"]
    out += [f"{b.id} sent {b.start - a.start:.0f} s after {a.id}" for a, b in zip(flow, flow[1:]) if b.start - a.start < policy.global_gap_s - EPS]
    paid = [s for s in flow if dag[s.id].credits]
    wave = 0
    for i, s in enumerate(paid):
        wave = wave + 1 if i and s.start - paid[i - 1].start < policy.wave_cooldown_s - EPS else 1
        if wave > policy.wave_max:
            out.append(f"{s.id} is number {wave} in its wave")
    if budget is not None and (spent := sum(t.credits for t in dag.values())) > budget:
        out.append(f"spends {spent} of {budget}")
    return out
