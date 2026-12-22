import json

import pytest
from pydantic import ValidationError

from framecraft.qa import ablation_harness as ab

LONG = "Always describe the light source before the subject.\nNever reuse a shot from an earlier film.\n"
SHORT = "Keep every answer short and check your work.\n"


@pytest.fixture
def reg():
    return ab.Prereg(conditions={"long": {"RULES.md": LONG}, "short": {"GUIDE.md": SHORT}}, task="Write a shot list for a tea film.\n", deliverables=("out.md",),
                     rubric={"clarity": 10, "accuracy": 10}, repeats=2, model="m1")


def log(run, tid, *extra, **init):
    box = run / "trials" / tid
    events = [{"type": "init", "cwd": str(box.resolve()), "model": "m1"} | init, *extra, {"type": "end", "ok": True}]
    (run / f"_private/transcripts/{tid}.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")


@pytest.fixture
def run(tmp_path, reg):
    r = tmp_path / "run"
    for tid in ab.prepare(r, reg):
        (r / "trials" / tid / "out.md").write_text(f"Shot list by {tid}, see RULES.md, commit 1a2b3c4d5e\n```\ncode\n```", encoding="utf-8")
        log(r, tid)
    return r


def trials(run):
    return json.loads((run / "_private/key.json").read_text(encoding="utf-8"))["trials"]


def test_full_run_keeps_long_set_only_with_margin(run, reg):
    packet = ab.pack(run, reg).read_text(encoding="utf-8")
    for secret in [*trials(run), "RULES.md", "GUIDE.md", "1a2b3c4d5e", str(run)]:
        assert secret not in packet
    ids = json.loads((run / "_private/blind.json").read_text(encoding="utf-8"))["ids"]
    judge = lambda long: {ids[t]: {"clarity": long if c == "long" else 5, "accuracy": 5} for t, c in trials(run).items()}  # noqa: E731
    assert ab.score(run, reg, [judge(7)])["keep"] == "long"
    assert ab.score(run, reg, [judge(6.5)])["keep"] == "short"
    assert ab.score(run, reg, [judge(9), judge(5)])["keep"] == "long"  # judges are averaged
    for bad in ([], [judge(11)], [{"CAND_01": {"clarity": 1, "accuracy": 1}}]):
        with pytest.raises(ValueError):
            ab.score(run, reg, bad)
    with pytest.raises(PermissionError):
        ab.score(run, reg.model_copy(update={"margin": 1}), [judge(7)])
    with pytest.raises(FileExistsError):
        ab.pack(run, reg)
    next((run / "trials").glob("*/out.md")).write_text("late edit", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after packing"):
        ab.score(run, reg, [judge(7)])


def tool(name="Read", output="", error=False, **inp):
    return {"type": "tool", "name": name, "input": inp, "output": output, "error": error}


@pytest.mark.parametrize("event, problem", [
    (tool(file_path="/etc/passwd"), "OUTSIDE_ACCESS"), (tool("Bash", command="cat ../t_other/out.md"), "OUTSIDE_ACCESS"),
    (tool("Bash", command="cat ~/notes.md"), "OUTSIDE_ACCESS"), (tool("Bash", command="ls 'E:\\\\other'"), "OUTSIDE_ACCESS"),
    (tool("Bash", command="cat /e/other/x"), "OUTSIDE_ACCESS"), (tool("Grep", pattern="x", output="the other condition"), None),
    (tool("Bash", command="echo ok > /dev/null"), None), (tool(file_path="/etc/passwd", error=True), None),
    (tool("WebFetch", url="https://example.com/a/b"), None),
])
def test_audit_access(run, reg, event, problem):
    tid = next(iter(trials(run)))
    log(run, tid, event)
    problems = ab.audit(run, reg)[tid]["problems"]
    assert (problem in " ".join(problems)) if problem else problems == []


def test_audit_leaks_tampering_and_incomplete_runs(run, reg):
    by = {c: t for t, c in trials(run).items()}
    log(run, by["short"], tool("Bash", command="env", output="x\n" + LONG))
    log(run, by["long"], tool(file_path="RULES.md", output=LONG))
    a = ab.audit(run, reg)
    assert a[by["short"]]["problems"] == ["CROSS_LEAK Bash"]
    assert a[by["long"]] == {"valid": True, "problems": [], "opened": ["RULES.md"]}
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        ab.pack(run, reg)
    log(run, by["long"], model="m2", cwd="/tmp")
    (run / "trials" / by["long"] / "RULES.md").write_text("changed", encoding="utf-8")
    text = " ".join(ab.audit(run, reg)[by["long"]]["problems"])
    assert all(p in text for p in ("CWD_MISMATCH", "MODEL_MISMATCH", "TAMPERED"))
    (run / f"_private/transcripts/{by['long']}.jsonl").unlink()
    assert ab.audit(run, reg)[by["long"]]["problems"] == ["TRANSCRIPT FileNotFoundError"]


def test_strip_identity():
    text = ("Generated with SomeTool\nby a.b@example.com using GPT-5 and claude opus 4.8 in /srv/x or /root/repo at 2026-01-02T03:04:05Z, "
            "color #1a2b3c4 stays, https://example.com/a stays")
    out = ab.strip_identity(text)
    assert not any(s in out for s in ("SomeTool", "a.b@", "GPT", "opus", "/root", "03:04"))
    assert "#1a2b3c4" in out and "https://example.com/a" in out


def test_prune_goes_from_longest_to_shortest():
    v = ab.prune_verdict({"a": [9], "b": [8], "c": [5]}, {"a": 3, "b": 2, "c": 1}, 2)
    assert [s["kept"] for s in v["steps"]] == ["b", "b"] and v["keep"] == "b"


@pytest.mark.parametrize("change", [{"deliverables": ("../x",)}, {"deliverables": ("TASK.md",)}, {"conditions": {"a": {"x": "1"}, "b": {"y": "2"}}},
                                    {"conditions": {"a": {"x": "1"}}}])
def test_prereg_rejects(reg, change):
    with pytest.raises(ValidationError):
        ab.Prereg(**{**reg.model_dump(), **change})


def test_prepare_refuses_a_used_folder(run, reg):
    with pytest.raises(FileExistsError):
        ab.prepare(run, reg)
