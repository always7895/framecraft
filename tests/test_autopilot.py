import json
import shutil

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import needs_font

from framecraft import cli
from framecraft.backends import JobSpec
from framecraft.backends.procedural import ProceduralBackend, ProceduralSpec, painter
from framecraft.media import probe, read_image
from framecraft.pipeline.autopilot import DEMO, Autopilot, Brief, from_topic
from framecraft.post.audio_master import master, score


def brief(**kw):
    return Brief.model_validate(json.loads(DEMO.read_text(encoding="utf-8")) | kw)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("示範") / "demo"
    code = cli.main(["autopilot", "--demo", "--out", str(out)])
    return code, out, json.loads((out / "report.json").read_text(encoding="utf-8"))


@needs_ffmpeg
@needs_font
def test_demo_runs_all_eight_stages_and_holds(demo):
    code, out, r = demo
    assert code == 0 and r["status"] == "HOLD", r["stages"][-1]
    assert [s["name"] for s in r["stages"]] == ["storyboard", "schedule", "shots", "look", "sound", "quality gates", "rules", "publish"]
    assert [s["status"] for s in r["stages"]] == ["PASS"] * 7 + ["HOLD"]
    for v in "AB":
        info = probe(out / f"film_{v}.mp4")
        assert (info["width"], info["height"], info["frames"], info["codec"], info["pix_fmt"], info["audio_codec"]) == (540, 960, 144, "h264", "yuv420p", "aac")
        film = r["stages"][5]["films"][v]
        assert film["retention"]["verdict"] == film["technical"]["verdict"] == "PASS" and film["technical"]["frozen_background"] == []
        assert min(film["retention"]["contrast"].values()) >= 4.5  # top, center and bottom are all used
        assert read_image(out / f"report_{v}.png").shape == (1120, 1600, 3)
    assert r["forecast"]["status"] == "UNVERIFIED"


@needs_ffmpeg
@needs_font
def test_demo_package_covers_six_platforms_and_sends_nothing(demo):
    _, out, r = demo
    rows = r["stages"][7]["platforms"]
    assert len(rows) == 6 and {x["status"] for x in rows} == {"dry_run"} and not list(out.rglob("receipt.json"))
    assert (out / "publish/video.mp4").read_bytes() == (out / "film_A.mp4").read_bytes()


@needs_ffmpeg
@needs_font
def test_second_run_reuses_shots_and_a_tampered_clip_is_rendered_again(demo, tmp_path):
    _, first, _ = demo
    shutil.copytree(first, tmp_path / "again")
    pilot = Autopilot(brief(), tmp_path / "again")
    pilot.route()
    pilot.storyboard()
    pilot.plan()
    assert pilot.twin == {"hook-b": "hook-a"} and pilot.render()["rendered"] == []
    (tmp_path / "again/clips/shot-02.mp4").write_bytes(b"x")
    assert pilot.render()["rendered"] == ["shot-02"]


@needs_ffmpeg
@needs_font
def test_cloud_shot_waits_then_continues_with_the_delivered_clip(tmp_path, capsys, frame_files, make_video):
    b = json.loads(DEMO.read_text(encoding="utf-8"))
    b["shots"][0] = {"picture": "Waves break on rocks", "cause": "Wind drives the swell", "seconds": 1, "kind": "video", "engine": "colab",
                     "start": str(frame_files[0]), "job": {"width": 720, "height": 1280}, "card": "Waves", "enter": "punch"}
    path = tmp_path / "b.json"
    path.write_text(json.dumps(b), encoding="utf-8")
    assert cli.main(["autopilot", str(path), "--out", str(tmp_path / "o")]) == 2
    assert "clips/shot-02.mp4" in capsys.readouterr().out
    r = json.loads((tmp_path / "o/report.json").read_text(encoding="utf-8"))
    assert r["status"] == "WAITING" and len(r["stages"]) == 3  # no film and no package from an unfinished set
    shutil.copyfile(make_video(moving(30, 540, 960)), tmp_path / "o/clips/shot-02.mp4")
    assert cli.main(["autopilot", str(path), "--out", str(tmp_path / "o")]) == 0
    r = json.loads((tmp_path / "o/report.json").read_text(encoding="utf-8"))
    assert r["status"] == "HOLD" and r["stages"][2]["rendered"] == []


def test_budget_stops_paid_shots(tmp_path, frame_files):
    b = json.loads(DEMO.read_text(encoding="utf-8"))
    b["shots"][0] = {"picture": "a", "cause": "b", "seconds": 4, "kind": "video", "engine": "flow", "start": str(frame_files[0]), "end": str(frame_files[1])}
    r = Autopilot(Brief.model_validate(b), tmp_path / "o").run()
    assert r["status"] == "FAIL" and "budget is 0" in r["stages"][-1]["detail"] and len(r["stages"]) == 2


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("change, stage, word", [
    ({"shots": [{"picture": "p", "cause": "c", "seconds": 1.5, "params": {"effect": "ribbons"}, "card": "Guaranteed viral"}]}, "rules", "UNVERIFIED_REACH"),
    ({"shots": [{"picture": "p", "cause": "c", "seconds": 1.5, "source": "still.mp4"}]}, "quality gates", "background frozen")])
def test_a_failed_gate_stops_before_the_package(change, stage, word, tmp_path, make_video, monkeypatch):
    if stage == "quality gates":
        change["shots"][0]["source"] = str(make_video(still_background(36, 540, 960)))
    pilot = Autopilot(brief(width=540, height=960, **change), tmp_path / "o", approve_publish=True)
    monkeypatch.setattr(pilot, "publish", lambda: pytest.fail("publish was reached"))
    r = pilot.run()
    last = r["stages"][-1]
    assert r["status"] == "FAIL" and last["name"] == stage and word in last["detail"]


def still_background(n, w, h):
    """A picture on the wall that never moves, behind a ball that does."""
    rng = np.random.default_rng(3)
    wall = np.kron(rng.integers(40, 200, (h // 20, w // 20, 3), np.uint8), np.ones((20, 20, 1), np.uint8))
    out = []
    for i in range(n):
        f = wall.copy()
        x = w // 3 + 4 * i
        f[h // 3:2 * h // 3, x:x + w // 6] = 240
        out.append(f)
    return out


def test_brief_rules():
    with pytest.raises(ValidationError, match="same length"):
        brief(hooks=[{"picture": "a", "cause": "b", "seconds": 2}, {"picture": "a", "cause": "b", "seconds": 1}])
    with pytest.raises(ValidationError, match="unknown engine"):
        brief(shots=[{"picture": "a", "cause": "b", "seconds": 2, "engine": "magic"}])
    with pytest.raises(ValidationError, match="unknown platforms"):
        brief(platforms=["myspace"])
    b = from_topic("How rivers bend")
    assert b.meta.title == "How rivers bend" and b.hooks[0].card != b.hooks[1].card and (b.width, b.height) == (1080, 1920)


def test_cli_wants_one_source_and_never_publishes_the_demo():
    for args in ([], ["--demo", "--topic", "x"], ["--demo", "--approve-publish"]):
        with pytest.raises(SystemExit):
            cli.main(["autopilot", *args])


@pytest.mark.parametrize("effect", ["nebula", "caustics", "ribbons", "network"])
def test_procedural_frames_are_deterministic_and_move(effect):
    a, b = (painter(ProceduralSpec(effect=effect), 180, 320, 5) for _ in range(2))
    first = a(0.0)
    assert (first == b(0.0)).all() and first.shape == (320, 180, 3)
    assert np.abs(a(1 / 24).astype(int) - first).mean() > 0.8 and first.std() > 5
    assert (painter(ProceduralSpec(effect=effect), 180, 320, 6)(0.0) != first).any() or effect == "caustics"  # caustics has no random part


def test_procedural_backend_refuses_bad_jobs(tmp_path):
    be = ProceduralBackend(tmp_path)
    text = " ".join(be.validate(JobSpec(id="a", project="p", kind="video", params={"effect": "fire"})))
    assert "cannot render kind video" in text and "effect" in text


@needs_ffmpeg
def test_master_reaches_the_target(tmp_path):
    r = master(score([0, 24, 50], 96, 24, tmp_path / "s.wav"), tmp_path / "m.wav")
    assert abs(r["lufs"] + 14) <= 0.5 and r["true_peak"] <= -1.2
    score([], 48, 24, tmp_path / "quiet.wav")
    with pytest.raises(ValueError, match="silent"):
        from framecraft.media import run, tool
        run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc", "-t", "2", str(tmp_path / "none.wav")])
        master(tmp_path / "none.wav", tmp_path / "n.wav")
