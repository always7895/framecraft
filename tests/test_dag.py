import random
from graphlib import CycleError
from itertools import combinations

import pytest

from framecraft.backends.flow import FlowPolicy
from framecraft.orchestration.cpm_dag import Slot, Task, critical_path, fund, index, schedule, select_projects, verify_schedule


def film(p, shots=2, **kw):
    out = []
    for i in range(shots):
        out += [Task(id=f"{p}k{i}", lane="flow", duration_s=60, project=p),
                Task(id=f"{p}v{i}", lane="flow", duration_s=300, project=p, credits=24, deps=(f"{p}k{i}",))]
    return [*out, Task(id=f"{p}3d", lane="colab", duration_s=1800, project=p), Task(id=f"{p}fx", lane="threejs", duration_s=200, project=p),
            Task(id=f"{p}asm", lane="local", duration_s=120, project=p, deps=(*(f"{p}v{i}" for i in range(shots)), f"{p}3d", f"{p}fx"))]


def test_critical_path_by_hand():
    dag = index([Task(id="a", lane="local", duration_s=3), Task(id="b", lane="colab", duration_s=5, deps=("a",)),
                 Task(id="c", lane="threejs", duration_s=2, deps=("a",)), Task(id="d", lane="local", duration_s=1, deps=("b", "c"))])
    r = critical_path(dag)
    assert r["makespan_s"] == 9 and r["path"] == ["a", "b", "d"] and r["slack"]["c"] == 3
    assert critical_path({})["path"] == []


def test_graph_errors():
    a = Task(id="a", lane="local", duration_s=1, deps=("b",))
    with pytest.raises(ValueError, match="missing"):
        index([a])
    with pytest.raises(CycleError):
        index([a, Task(id="b", lane="local", duration_s=1, deps=("a",))])
    with pytest.raises(ValueError, match="duplicate"):
        index([Task(id="x", lane="local", duration_s=1)] * 2)
    with pytest.raises(ValueError, match="only flow"):
        index([Task(id="x", lane="colab", duration_s=1, credits=1)])


def test_mixed_films_schedule_is_valid_and_parallel():
    dag = index([*film("a"), *film("b"), *film("c")])
    slots = schedule(dag, budget=144)
    assert verify_schedule(dag, slots, budget=144) == []
    end = max(s.end for s in slots)
    assert critical_path(dag)["makespan_s"] <= end < sum(t.duration_s for t in dag.values()) + 3000
    with pytest.raises(ValueError, match="budget"):
        schedule(dag, budget=143)


def test_free_edit_fills_the_cooldown():
    dag = index([*(Task(id=f"v{i}", lane="flow", duration_s=10, project=f"v{i}", credits=24) for i in range(6)),
                 Task(id="edit", lane="flow", duration_s=10, project="e")])
    s = {x.id: x.start for x in schedule(dag)}
    paid = sorted(v for k, v in s.items() if k != "edit")
    assert paid[5] - paid[4] == 3000 and paid[4] < s["edit"] < paid[5]


def test_verifier_catches_each_violation():
    dag = index([*film("a"), *film("b")])
    good = schedule(dag)
    assert verify_schedule(dag, good[1:])
    by = {s.id: s for s in good}
    for k in by:
        moved = {**by, k: Slot(id=k, start=by[k].start - 1, end=by[k].end - 1)} if by[k].start else None
        if moved and (dag[k].deps or dag[k].lane == "flow"):
            verify_schedule(dag, moved.values())  # may be legal; must not crash
    squeezed = [Slot(id=s.id, start=0, end=dag[s.id].duration_s) for s in good]
    text = " ".join(verify_schedule(dag, squeezed, budget=1))
    for part in ("before", "sent 0 s after", "two Flow jobs", "colab runs 2", "spends"):
        assert part in text


@pytest.mark.parametrize("seed", range(40))
def test_random_graphs(seed):
    rng = random.Random(seed)
    tasks = []
    for i in range(rng.randint(1, 30)):
        lane = rng.choice(["flow", "flow", "colab", "comfy_remote", "threejs", "local"])
        tasks.append(Task(id=f"t{i}", lane=lane, duration_s=rng.choice([0, 1, 60, 700, 4000]), project=rng.choice("abc"), not_before=rng.choice([0, 0, 500]),
                          credits=24 if lane == "flow" and rng.random() < 0.6 else 0, deps=tuple(t.id for t in rng.sample(tasks, min(len(tasks), rng.randint(0, 2))))))
    dag = index(tasks)
    cap = {"flow": rng.randint(1, 4), "colab": rng.randint(1, 2)}
    slots = schedule(dag, capacity=cap)
    assert verify_schedule(dag, slots, capacity=cap) == []
    assert max(s.end for s in slots) >= critical_path(dag)["makespan_s"] - 1e-6
    assert slots == schedule(dag, capacity=cap)


@pytest.mark.parametrize("seed", range(20))
def test_knapsack_matches_brute_force(seed):
    rng = random.Random(seed)
    cost = {f"p{i}": 24 * rng.randint(0, 8) for i in range(8)}
    value = {p: rng.randint(1, 9) for p in cost}
    dag = index(Task(id=p, lane="flow", duration_s=1, project=p, credits=c) for p, c in cost.items())
    budget = rng.randint(0, 600)
    got = select_projects(dag, budget, value)
    best = max(sum(value[p] for p in c) for n in range(9) for c in combinations(cost, n) if sum(cost[p] for p in c) <= budget)
    assert sum(value[p] for p in got) == best and sum(cost[p] for p in got) <= budget
    assert {t.project for t in fund(dag, got).values()} == set(got)


def test_fund_refuses_a_broken_dependency():
    dag = index([Task(id="a", lane="local", duration_s=1, project="a"), Task(id="b", lane="local", duration_s=1, project="b", deps=("a",))])
    with pytest.raises(ValueError, match="missing"):
        fund(dag, ["b"])


def test_policy_is_configurable():
    dag = index(Task(id=f"v{i}", lane="flow", duration_s=1, project=f"v{i}", credits=10) for i in range(3))
    p = FlowPolicy(global_gap_s=1, wave_max=1, wave_cooldown_s=100)
    assert [s.start for s in schedule(dag, policy=p)] == [0, 100, 200]
