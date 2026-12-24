import functools
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import needs_font
from test_publish import tiktok

from framecraft import cli, media
from framecraft.backends import JobSpec
from framecraft.backends.procedural import ProceduralBackend, ProceduralSpec, painter
from framecraft.backends.registry import BACKENDS, native
from framecraft.media import find_tool, probe, read_image, sha256_file
from framecraft.pipeline import autopilot
from framecraft.pipeline.autopilot import DEMO, Autopilot, Brief, cache_key, from_template
from framecraft.pipeline.timing import resolve_timing
from framecraft.post import master_assembler
from framecraft.post.audio_master import master, score
from framecraft.publish import PLATFORMS, publish_all
from framecraft.qa.declarative_eval import PRESETS


def brief(**kw):
    return Brief.model_validate(json.loads(DEMO.read_text(encoding="utf-8")) | kw)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    out = tmp_path_factory.mktemp("示範") / "demo"
    code = cli.main(["autopilot", "--demo", "--ab", "--out", str(out)])
    return code, out, json.loads((out / "report.json").read_text(encoding="utf-8"))


@needs_ffmpeg
@needs_font
def test_demo_runs_all_eight_stages_and_holds(demo):
    code, out, r = demo
    assert code == 0 and r["status"] == "HOLD", r["stages"][-1]
    assert [s["name"] for s in r["stages"]] == ["timing", "routing", "storyboard", "schedule", "shots", "look", "sound", "quality gates", "rules", "publish"]
    assert [s["status"] for s in r["stages"]] == ["PASS"] * 9 + ["HOLD"]
    assert [s["stage"] for s in r["stages"]] == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8] and r["schema_version"] == 1 and r["error_code"] == ""
    for v in "AB":
        info = probe(out / f"film_{v}.mp4")
        assert (info["width"], info["height"], info["frames"], info["codec"], info["pix_fmt"], info["audio_codec"]) == (540, 960, 144, "h264", "yuv420p", "aac")
        film = r["stages"][7]["films"][v]
        assert film["structure"]["verdict"] == film["technical"]["verdict"] == "PASS" and film["technical"]["frozen_background"] == []
        assert min(film["structure"]["contrast"].values()) >= 4.5  # top, center and bottom are all used
        assert film["structure"]["sync"]["sync_evidence"] == "by_construction"  # the score was built from the cuts
        assert json.loads((out / f"film_{v}.timeline.json").read_text(encoding="utf-8"))["audio"].endswith(f"master_{v}.wav") and (out / f"master_{v}.wav").is_file()
        assert read_image(out / f"report_{v}.png").shape == (1120, 1600, 3)
    assert r["forecast"]["status"] == "UNVERIFIED"


@needs_ffmpeg
@needs_font
def test_demo_package_covers_six_platforms_and_sends_nothing(demo):
    _, out, r = demo
    rows = r["stages"][-1]["platforms"]
    assert len(rows) == 6 and {x["status"] for x in rows} == {"dry_run"} and not list(out.rglob("receipt*.json"))
    assert (out / "publish/video.mp4").read_bytes() == (out / "film_A.mp4").read_bytes()


@needs_ffmpeg
@needs_font
def test_second_run_reuses_shots_and_a_tampered_clip_is_rendered_again(demo, tmp_path):
    _, first, _ = demo
    shutil.copytree(first, tmp_path / "again")
    pilot = Autopilot(brief(), tmp_path / "again", ab=True)
    pilot.resolve()
    pilot.route()
    pilot.storyboard()
    pilot.plan()
    assert pilot.twin == {"hook-b": "hook-a"} and pilot.render()["rendered"] == []
    (tmp_path / "again/clips/shot-02.mp4").write_bytes(b"x")
    assert pilot.render()["rendered"] == ["shot-02"]


# ---------- approval: the very file that was on HOLD ----------
@pytest.fixture
def approve(demo, tmp_path, monkeypatch):
    """approve(*options) runs the command on a copy of the demo on HOLD. TikTok is the only platform with a token, and web records what it gets."""
    out = tmp_path / "hold"
    shutil.copytree(demo[1], out)
    web = tiktok("PROCESSING_UPLOAD")
    web.answers = list(web.answers)
    monkeypatch.setenv("FRAMECRAFT_TIKTOK_TOKEN", "t0ken-for-tests")
    fakes = {n: functools.partial(c, http=web, sleep=lambda s: None) for n, c in PLATFORMS.items()}
    monkeypatch.setattr(autopilot, "publish_all", functools.partial(publish_all, publishers=fakes))
    for owner, name in ((autopilot, "assemble"), (autopilot.audio_master, "master"), (autopilot.vqa_gate, "run_gate"), (autopilot.structure_gate, "run_gate"),
                        (autopilot.hook_gate, "run_gate"), (Autopilot, "render")):
        monkeypatch.setattr(owner, name, lambda *a, **k: pytest.fail("an approval made something"))

    def go(*options, brief=out / "brief.json"):
        return cli.main(["autopilot", str(brief), "--out", str(out), "--approve-publish", *options])

    go.out, go.web = out, web
    return go


def uploads(web):
    return [body for method, _, _, body in web.calls if method == "PUT"]


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("options, name", [((), "film_A.mp4"), (("--ab", "--variant", "B"), "film_B.mp4")])
def test_an_approval_sends_the_film_that_was_on_hold_and_makes_nothing(approve, options, name):
    hold = (approve.out / "report.json").read_bytes()
    film, other = ((approve.out / f"film_{v}.mp4").read_bytes() for v in ("AB" if name == "film_A.mp4" else "BA"))
    assert approve(*options) == 2  # TikTok is still working on it
    assert uploads(approve.web) == [film] and film != other and (approve.out / name).read_bytes() == film
    r = json.loads((approve.out / f"publish_report_{name[5]}.json").read_text(encoding="utf-8"))
    row = r["stages"][0]
    assert (r["status"], r["error_code"], len(r["stages"]), row["film"]) == ("WAITING", "PUBLISH_PROCESSING", 1, name)
    assert row["sha256"] == json.loads(hold)["stages"][7]["films"][name[5]]["sha256"] == sha256_file(approve.out / name)
    assert r["brief_sha256"] == json.loads(hold)["brief_sha256"] == sha256_file(approve.out / "brief.json")
    assert (approve.out / "report.json").read_bytes() == hold  # so the same command can ask again
    approve.web.answers[-1] = ("status/fetch", {"error": {"code": "ok"}, "data": {"status": "SEND_TO_USER_INBOX"}})
    assert approve(*options) == 0 and uploads(approve.web) == [film]


def change_brief(out):
    b = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    b["meta"]["title"] = "Another title"
    (out / "brief.json").write_text(json.dumps(b), encoding="utf-8")


def change_film(out):
    with open(out / "film_A.mp4", "r+b") as f:
        f.seek(-1, 2)
        last = f.read(1)
        f.seek(-1, 2)
        f.write(bytes([last[0] ^ 1]))


def change_report(out, **new):
    r = json.loads((out / "report.json").read_text(encoding="utf-8"))
    (out / "report.json").write_text(json.dumps(r | new), encoding="utf-8")


def forget(out, field):
    stages = json.loads((out / "report.json").read_text(encoding="utf-8"))["stages"]
    del stages[-1][field]
    change_report(out, stages=stages)


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("change, why", [
    (change_brief, "not the one this film was made from"), (change_film, "not the file that passed the gates"), (lambda out: (out / "film_A.mp4").unlink(), "not the file"),
    (lambda out: (out / "report.json").unlink(), "no finished film on HOLD"), (lambda out: (out / "report.json").write_text("{", encoding="utf-8"), "no finished film on HOLD"),
    (lambda out: (out / "provenance.json").unlink(), "no finished film on HOLD"), (lambda out: change_report(out, status="FAIL"), "ended with FAIL"),
    (lambda out: change_report(out, stages=[]), "made no film A"),
    (lambda out: (out / "provenance.json").write_text((out / "provenance.json").read_text(encoding="utf-8") + " ", encoding="utf-8"), "provenance.json is not the one"),
    (lambda out: forget(out, "provenance_sha256"), "an older version of FrameCraft")])
def test_an_approval_without_the_watched_film_is_refused(approve, capsys, change, why):
    change(approve.out)
    before = {p: p.stat().st_mtime_ns for p in approve.out.rglob("*")}
    assert approve() == 1
    said = capsys.readouterr().out
    assert "APPROVAL_STALE" in said and why in said and "Run again without --approve-publish" in said
    assert approve.web.calls == [] and before == {p: p.stat().st_mtime_ns for p in approve.out.rglob("*")}


@needs_ffmpeg
@needs_font
def test_an_approval_after_the_rules_changed_is_refused(approve, tmp_path, monkeypatch, capsys):
    """The brief names the same rules as before; only what is in their file is new."""
    rules = Path(PRESETS["general_creative"]).read_text(encoding="utf-8")
    (tmp_path / "rules.yaml").write_text(rules.replace("rules:\n", "rules:\n  - {id: NEW, type: forbid_regex, value: 'a word that is forbidden now'}\n", 1), encoding="utf-8")
    monkeypatch.setitem(PRESETS, "general_creative", tmp_path / "rules.yaml")
    assert approve() == 1 and "are not the ones this film was checked with" in capsys.readouterr().out and approve.web.calls == []


@needs_ffmpeg
@needs_font
def test_a_platform_that_refuses_the_film_does_not_stop_the_others(approve, monkeypatch, capsys):
    monkeypatch.setattr(PLATFORMS["youtube_shorts"], "max_s", 1)  # as with a film of 75 s
    pilot = Autopilot(Brief.model_validate_json((approve.out / "brief.json").read_bytes()), approve.out, ab=True)
    row = pilot.package(autopilot.Provenance.model_validate_json((approve.out / "provenance.json").read_bytes()))
    assert (row["status"], row["error_code"]) == ("HOLD", "") and "youtube_shorts: duration" in row["detail"] and "tiktok" not in row["detail"]
    assert approve.web.calls == []
    assert approve() == 2 and len(uploads(approve.web)) == 1  # TikTok is still working on it, so ask again
    approve.web.answers[-1] = ("status/fetch", {"error": {"code": "ok"}, "data": {"status": "SEND_TO_USER_INBOX"}})
    assert approve() == 1 and len(uploads(approve.web)) == 1  # TikTok is done, and what is left to say is YouTube
    r = json.loads((approve.out / "publish_report_A.json").read_text(encoding="utf-8"))
    states = {p["platform"]: p["status"] for p in r["stages"][0]["platforms"]}
    assert r["error_code"] == "PUBLISH_BLOCKED" and states["youtube_shorts"] == "blocked" and states["tiktok"] == "drafted"


def test_an_approval_before_any_run_is_refused_and_leaves_no_folder(tmp_path):
    r = Autopilot(brief(), tmp_path / "new", approve_publish=True).run()
    assert (r["status"], r["error_code"]) == ("FAIL", "APPROVAL_STALE") and not (tmp_path / "new").exists()


@needs_ffmpeg
@needs_font
def test_a_film_that_changes_while_it_is_copied_is_not_sent(approve, monkeypatch):
    from framecraft.publish import package
    monkeypatch.setattr(package.shutil, "copyfile", lambda a, b, real=shutil.copyfile: (change_film(approve.out), real(a, b)))
    assert approve() == 1 and approve.web.calls == []


# ---------- an unchanged brief keeps its master and film ----------
@needs_ffmpeg
@needs_font
def test_an_unchanged_brief_encodes_nothing_again_and_any_change_does(demo, tmp_path, monkeypatch):
    out, done = tmp_path / "again", []
    shutil.copytree(demo[1], out)
    before = sha256_file(out / "film_A.mp4")
    monkeypatch.setattr(autopilot, "assemble", lambda *a, real=autopilot.assemble, **k: done.append("film") or real(*a, **k))
    monkeypatch.setattr(autopilot.audio_master, "master", lambda *a, real=master, **k: done.append("master") or real(*a, **k))

    def again(b):
        done.clear()
        r = Autopilot(b, out).run()
        assert r["status"] == "HOLD", r["stages"][-1]
        return done, r["stages"][6]["films"]["A"]["reused"], r["stages"][7]["films"]["A"]

    b = Brief.model_validate_json((out / "brief.json").read_bytes())
    made, master_kept, film = again(b)  # in another folder than before
    assert made == [] and master_kept and film["reused"] and film["sha256"] == before == sha256_file(out / "film_A.mp4") and film["technical"]["fails"] == []
    monkeypatch.setattr(autopilot, "__version__", "0.0.0")
    assert again(b)[0] == ["master", "film"]
    change_film(out)
    assert again(b)[0] == ["film"]
    (out / "master_A.made.json").write_text("[]", encoding="utf-8")
    assert again(b)[0] == ["master"]
    card = b.model_copy(update={"shots": (b.shots[0].model_copy(update={"card": "Light bends"}), *b.shots[1:])})
    made, _, film = again(card)
    assert made == ["film"] and film["sha256"] != before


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
    assert r["status"] == "WAITING" and r["error_code"] == "CLIP_MISSING" and len(r["stages"]) == 5  # no film and no package from an unfinished set
    shutil.copyfile(make_video(moving(40, 720, 1280), fps=30), tmp_path / "o/clips/shot-02.mp4")
    assert cli.main(["autopilot", str(path), "--out", str(tmp_path / "o")]) == 1
    r = json.loads((tmp_path / "o/report.json").read_text(encoding="utf-8"))
    last = r["stages"][-1]
    assert last["name"] == "publish" and r["error_code"] == "RIGHTS_BLOCKED" and r["stages"][4]["rendered"] == [] and r["stages"][4]["converted"] == ["shot-02"]
    assert "shot-02: commercial use unknown" in last["detail"] and "shot-02-start: commercial use unknown" in last["detail"]
    assert (tmp_path / "o/film_A.mp4").is_file() and not (tmp_path / "o/film_B.mp4").exists()  # one film unless --ab
    b["assets"] = [{"asset_id": "shot-02", "commercial_use": "allowed", "license_id": "own work"}, {"asset_id": "shot-02-start", "commercial_use": "allowed"}]
    path.write_text(json.dumps(b), encoding="utf-8")
    assert cli.main(["autopilot", str(path), "--out", str(tmp_path / "o")]) == 0
    record = {a["asset_id"]: a for a in json.loads((tmp_path / "o/provenance.json").read_text(encoding="utf-8"))["assets"]}
    assert record["shot-02"]["origin"] == "provided" and record["shot-02"]["provider"] == "" and record["shot-02"]["parents"] == ["shot-02-start"]
    assert record["hook-a"]["origin"] == "generated" and record["hook-a"]["provider"] == "procedural" and len(record["hook-a"]["workflow_sha256"]) == 64
    assert record["film-A"]["sha256"] == sha256_file(tmp_path / "o/film_A.mp4") and record["score-A"]["origin"] == "synthesized"


def test_budget_stops_paid_shots(tmp_path, frame_files):
    b = json.loads(DEMO.read_text(encoding="utf-8"))
    b["shots"][0] = {"picture": "a", "cause": "b", "seconds": 4, "kind": "video", "engine": "flow", "start": str(frame_files[0]), "end": str(frame_files[1])}
    r = Autopilot(Brief.model_validate(b), tmp_path / "o").run()
    assert r["status"] == "FAIL" and "budget is 0" in r["stages"][-1]["detail"] and r["error_code"] == "BUDGET_EXCEEDED" and len(r["stages"]) == 4


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("change, stage, word", [
    ({"shots": [{"picture": "p", "cause": "c", "seconds": 1.5, "params": {"effect": "ribbons"}, "card": "Guaranteed viral"}]}, "rules", "UNVERIFIED_REACH"),
    ({"shots": [{"picture": "p", "cause": "c", "seconds": 1.5, "source": "still.mp4"}]}, "quality gates", "background frozen")])
def test_a_failed_gate_stops_before_the_package(change, stage, word, tmp_path, make_video, monkeypatch):
    if stage == "quality gates":
        change["shots"][0]["source"] = str(make_video(still_background(36, 540, 960)))
    pilot = Autopilot(brief(width=540, height=960, **change), tmp_path / "o")
    monkeypatch.setattr(pilot, "publish", lambda: pytest.fail("publish was reached"))
    r = pilot.run()
    last = r["stages"][-1]
    assert r["status"] == "FAIL" and last["name"] == stage and word in last["detail"] and r["error_code"] == ("RULES" if stage == "rules" else "QUALITY_GATE")
    assert pilot.engine["shot-02"] == ("procedural" if stage == "rules" else "source")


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
    with pytest.raises(ValidationError, match="needs a source file"):
        brief(shots=[{"picture": "a", "cause": "b", "seconds": 2, "engine": "source"}])
    with pytest.raises(ValidationError, match="nothing in the brief"):
        brief(assets=[{"asset_id": "typo"}])
    with pytest.raises(ValueError, match="two hooks"):
        Autopilot(brief(hooks=[{"picture": "a", "cause": "b", "seconds": 2}]), "x", ab=True)
    b = from_template("How rivers bend")
    assert b.meta.title == "How rivers bend" and b.hooks[0].card != b.hooks[1].card and (b.width, b.height) == (1080, 1920)


def test_cli_wants_one_source_and_never_publishes_the_demo():
    for args in ([], ["--demo", "--template", "x"], ["--demo", "--approve-publish"], ["--template", "x", "--approve-publish"],
                 ["--topic", "x", "--approve-publish"], ["--topic", "x", "--demo"], ["--demo", "--llm"]):
        with pytest.raises(SystemExit):
            cli.main(["autopilot", *args])


# ---------- ids, timing, cache ----------
def test_shots_get_stable_ids_that_are_written_back():
    one = {"picture": "a", "cause": "b", "seconds": 1, "params": {"effect": "ribbons"}}
    b = brief(shots=[one, {**one, "id": "finale"}, one])
    assert [s.id for s in (*b.hooks, *b.shots)] == ["hook-a", "hook-b", "shot-02", "finale", "shot-04"]
    again = json.loads(b.model_dump_json())
    again["shots"] = [again["shots"][2], one, *again["shots"][:2]]  # reordered, with a new shot in between
    assert [s.id for s in Brief.model_validate(again).shots] == ["shot-04", "shot-03", "shot-02", "finale"]
    with pytest.raises(ValidationError, match="duplicate shot id"):
        brief(shots=[{**one, "id": "x"}, {**one, "id": "x"}])


def test_timing_is_settled_before_any_engine_is_chosen(tmp_path, monkeypatch):
    t = resolve_timing(brief(), "AB")
    assert [s.id for s in t["B"].shots] == ["hook-b", "shot-02", "shot-03", "shot-04"] and t["A"].starts == t["B"].starts == [0, 48, 72, 114] and t["A"].total_frames == 144
    monkeypatch.setitem(autopilot.ENGINES, "fx", ())
    r = Autopilot(brief(), tmp_path / "o").run()
    assert [s["name"] for s in r["stages"]] == ["timing", "routing"] and r["stages"][0]["frames"] == 144 and r["error_code"] == "ENGINE_UNAVAILABLE"
    written = json.loads((tmp_path / "o/report.json").read_text(encoding="utf-8"))  # an error is in the report too
    assert written["status"] == "FAIL" and [s["id"] for s in json.loads((tmp_path / "o/brief.json").read_text(encoding="utf-8"))["shots"]] == ["shot-02", "shot-03", "shot-04"]


def test_a_new_optional_job_field_keeps_every_cache_key():
    class NextJobSpec(JobSpec):
        lora: str | None = None
        quality: int = 5

    data = {"id": "shot-02", "project": "p", "kind": "fx", "width": 540, "height": 960, "num_frames": 24, "seed": 21, "params": {"effect": "caustics"}}
    key = cache_key("procedural", JobSpec(**data), "workflow")
    assert key == "06b9449640e91a6088c661abc109ab36dd3604331a1cdf48243039e01705333a"  # raise CACHE_VERSION when this has to change
    assert cache_key("procedural", NextJobSpec(**data), "workflow") == key
    assert cache_key("procedural", JobSpec(**data, fps=24, prompt=""), "workflow") == key  # a default that is written out is still the default
    for other in (cache_key("procedural", NextJobSpec(**data, quality=6), "workflow"), cache_key("procedural", JobSpec(**data), "new workflow"),
                  cache_key("threejs", JobSpec(**data), "workflow")):
        assert other != key


def test_frame_rules_come_from_the_registry():
    assert native("colab", "video", {}, 48, 24) == (49, 24) and native("comfy_local", "video", {"engine": "ltx"}, 48, 24) == (49, 24)
    assert native("comfy_local", "video", {"engine": "ltx"}, 50, 24) == (57, 24) and native("comfy_local", "video", {}, 50, 24) == (53, 24)
    assert native("flow", "video", {}, 60, 30) == (48, 24) and native("procedural", "fx", {}, 60, 30) == (60, 30)


def test_a_backend_that_is_added_to_the_registry_is_accepted_everywhere(monkeypatch):
    from framecraft.orchestration.cpm_dag import Task
    monkeypatch.setitem(BACKENDS, "my_renderer", BACKENDS["procedural"].__class__("procedural", "ProceduralBackend", "local CPU", "nothing"))
    assert brief(shots=[{"picture": "a", "cause": "b", "seconds": 2, "engine": "my_renderer"}]).shots[0].engine == "my_renderer"
    assert Task(id="a", lane="my_renderer", duration_s=1).lane == "my_renderer"


# ---------- own clips and own sound ----------
@needs_ffmpeg
@needs_font
def test_own_clip_with_trim_locked_camera_and_own_mix(tmp_path, make_video):
    clip = make_video(still_background(60, 540, 960), fps=30)
    shot = {"picture": "p", "cause": "c", "seconds": 1.5, "camera": "locked", "source": {"path": str(clip), "in_s": 0.4, "sha256": sha256_file(clip), "asset_id": "stock-7"}}
    rest = {"picture": "p", "cause": "c", "seconds": 1, "params": {"effect": "ribbons"}}
    mix = score([0, 48, 84], 108, 24, tmp_path / "mix.wav")
    own = [{"asset_id": x, "commercial_use": "allowed"} for x in ("stock-7", "audio")]
    b = brief(shots=[shot, rest], audio=str(mix), assets=own)
    r = Autopilot(b, tmp_path / "o").run()
    assert r["status"] == "HOLD", r["stages"][-1]["detail"]
    film = r["stages"][7]["films"]["A"]
    assert "locked shot" in " ".join(film["warnings"]) and film["structure"]["sync"]["sync_evidence"] == "measured" and r["stages"][6]["sync_evidence"] == "measured"
    record = {a["asset_id"]: a for a in json.loads((tmp_path / "o/provenance.json").read_text(encoding="utf-8"))["assets"]}
    assert record["stock-7"]["sha256"] == sha256_file(clip) and record["stock-7"]["origin"] == "provided"
    assert set(record["film-A"]["parents"]) == {"hook-a", "stock-7", "shot-03", "audio"}

    long = score([0], 200, 24, tmp_path / "long.wav")
    r = Autopilot(b.model_copy(update={"audio": b.audio.model_copy(update={"path": long})}), tmp_path / "o").run()
    assert (r["status"], r["error_code"], r["stages"][-1]["name"]) == ("FAIL", "AUDIO_LENGTH", "sound")
    clip.write_bytes(b"other")
    r = Autopilot(b, tmp_path / "o").run()
    assert r["error_code"] == "ENGINE_UNAVAILABLE" and "hash mismatch" in r["stages"][-1]["detail"]


@needs_ffmpeg
def test_demo_runs_without_ffprobe_and_without_a_cjk_font(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "find_tool", lambda name, real=find_tool: None if name == "ffprobe" else real(name))
    monkeypatch.setattr(master_assembler, "FONTS", ())
    monkeypatch.delenv("FRAMECRAFT_FONT", raising=False)
    assert cli.main(["autopilot", "--demo", "--out", str(tmp_path / "d")]) == 0
    assert (tmp_path / "d/film_A.mp4").is_file() and not (tmp_path / "d/film_B.mp4").exists()


@pytest.mark.parametrize("states, status, code", [
    (["published", "package_only"], "PASS", ""), (["processing", "published"], "WAITING", "PUBLISH_PROCESSING"), (["unknown"], "FAIL", "PUBLISH_UNKNOWN"),
    (["failed", "processing"], "FAIL", "PUBLISH_FAILED"), (["blocked"], "FAIL", "PUBLISH_BLOCKED"),
    (["blocked", "failed"], "FAIL", "PUBLISH_FAILED"), (["blocked", "unknown"], "FAIL", "PUBLISH_UNKNOWN"), (["blocked", "processing"], "WAITING", "PUBLISH_PROCESSING"),
    (["blocked", "dry_run"], "HOLD", ""), (["dry_run"], "HOLD", "")])
def test_publish_results_have_stable_codes(states, status, code, tmp_path, monkeypatch):
    from framecraft.publish import PublishResult
    pilot, film = Autopilot(brief(), tmp_path), tmp_path / "film_A.mp4"
    film.write_bytes(b"x")
    asset = {"asset_id": "film-A", "sha256": sha256_file(film), "role": "film", "origin": "assembled", "commercial_use": "allowed"}
    monkeypatch.setattr(pilot, "provenance", lambda: autopilot.Provenance(assets=[asset]))
    monkeypatch.setattr(autopilot, "publish_all", lambda *a, **k: [PublishResult(platform=f"p{i}", status=s) for i, s in enumerate(states)])
    r = pilot.publish()
    assert (r["status"], r["error_code"]) == (status, code)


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
