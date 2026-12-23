"""hook-gate, hooks, compose and what they leave in the files of a run."""
import json

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from test_assembler import cut, needs_font, tl
from test_autopilot import brief

from framecraft import cli
from framecraft.audio.words import Word, Words
from framecraft.media import atomic_write_json, probe, sha256_file, write_image
from framecraft.pipeline.autopilot import Autopilot, Brief, BriefShot
from framecraft.planner.hooks import variants
from framecraft.post import compose
from framecraft.post.master_assembler import Card
from framecraft.qa.hook_gate import density, run_gate

TEMPLATES = sorted((ROOT / "examples/templates").iterdir())
W, H = 360, 640


# ---------- hook-gate ----------
def spoken(path, start, source="manual"):
    atomic_write_json(path, Words(timing_source=source, words=(Word(word="Go", start_s=start, end_s=start + 0.2, segment_id="s"),)).model_dump(mode="json"))
    return path


@needs_ffmpeg
def test_hook_codes(make_video, tmp_path, capsys):
    black = np.zeros((H, W, 3), np.uint8)
    bad = make_video([black] * 3 + moving(45, W, H), audio="aevalsrc=0:d=2")
    late = [Card(text="many words " * 9, first=20, last=30, size=0.04), Card(text="很多很多很多很多很多很多字", first=32, last=40, size=0.04)]
    r = run_gate(bad, tl([cut("a", 0, 47, bad)], 48, cards=late), spoken(tmp_path / "w.json", 0.9))
    assert r["fails"] == ["HOOK_BLACK: black frames [0, 1, 2] in the first 3 s"] and r["verdict"] == "FAIL" and r["limits"] == r["forecast"]["status"] == "UNVERIFIED"
    assert [x.split(":")[0] for x in r["warnings"]] == ["HOOK_TEXT_LATE", "HOOK_TEXT_DENSE", "HOOK_TEXT_DENSE", "HOOK_VOICE_LATE", "HOOK_SILENT"]
    assert "words per second" in r["warnings"][1] and "characters per second" in r["warnings"][2]
    good = make_video(moving(48, W, H), audio="sine=frequency=300")
    r = run_gate(good, tl([cut("a", 0, 47, good)], 48, cards=[Card(text="Go", first=2, last=40)]), spoken(tmp_path / "w.json", 0.9, "script_estimated"))
    assert (r["fails"], r["warnings"], r["verdict"]) == ([], [], "PASS") and r["unmeasured"] == ["HOOK_VOICE_LATE: the word times are estimated from the script"]
    assert cli.main(["hook-gate", str(bad)]) == 1 and "HOOK_BLACK" in capsys.readouterr().out
    assert cli.main(["hook-gate", str(good), "--json"]) == 0 and len(json.loads(capsys.readouterr().out)["unmeasured"]) == 2


def test_density_counts_scripts_apart():
    assert density("Don't stop 停下來", 2) == {"cjk_per_s": 1.5, "latin_per_s": 1.0}


# ---------- hooks ----------
def test_hooks_writes_one_brief_per_single_change(tmp_path, capsys):
    axes = tmp_path / "axes.json"
    axes.write_text(json.dumps({"card": ["Look closer", "What is this?"], "params.effect": ["nebula", "ribbons", "network"]}), encoding="utf-8")
    argv = ["hooks", str(ROOT / "examples/brief.json"), "--axes", str(axes), "--out", str(tmp_path / "o")]
    assert cli.main(argv) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["changed"] for r in rows] == [["card"], ["params.effect"], ["params.effect"]] and json.loads((tmp_path / "o/matrix.json").read_text(encoding="utf-8")) == rows
    for r in rows:
        b = Brief.model_validate_json((tmp_path / "o" / r["brief"]).read_bytes())
        control, other = b.hooks
        assert (control.card, control.params["effect"]) == ("Look closer", "nebula")
        assert len([k for k in BriefShot.model_fields if k != "id" and getattr(control, k) != getattr(other, k)]) == 1 and r["forecast"]["views"] is None
    assert cli.main(argv) == 1 and "is not empty" in capsys.readouterr().err


@pytest.mark.parametrize("axes", [{"sound": ["a", "b"]}, {"params.": ["a", "b"]}, {"picture": ["a", "b"]}, {"card": ["a"]}, {"card": ["a", "a"]}, {"enter": ["cut", "wipe"]}])
def test_axes_without_a_real_difference_are_refused(axes):
    with pytest.raises(ValueError):
        variants(brief(), axes)


def test_the_variant_speaks_and_has_the_rights_of_its_control():
    b = brief(voiceover={"segments": [{"id": "a", "shot_id": "hook-a", "text": "Hi", "audio_path": "a.wav"}, {"id": "b", "shot_id": "hook-b", "text": "Ho", "provider": "silent"},
                                      {"id": "c", "shot_id": "shot-02", "text": "Hm", "provider": "silent"}]},
              assets=[{"asset_id": "voice-a", "commercial_use": "allowed"}, {"asset_id": "voice-b", "commercial_use": "allowed"}])
    (row,) = variants(b, {"card": ["One", "Two"]})
    made = row["brief"]
    assert [(v.id, v.shot_id, v.asset_id) for v in made.voiceover.segments] == [("a", "hook-a", "voice-a"), ("c", "shot-02", "voice-c"), ("a-b", "hook-b", "voice-a")]
    assert [a.asset_id for a in made.assets] == ["voice-a"]


# ---------- compose ----------
@needs_ffmpeg
def test_compose_makes_an_ordinary_clip_and_names_computed_motion(make_video, tmp_path, capsys):
    film, short, picture = make_video(moving(30, 640, 360)), make_video(moving(10, W, H)), tmp_path / "圖.png"
    write_image(picture, moving(1, 500, 700)[0])
    pip, split = tmp_path / "pip.mp4", tmp_path / "split.mp4"
    assert cli.main(["compose", "pip", str(film), str(film), "--out", str(pip), "--seconds", "1", "--size", "360x640"]) == 0
    assert cli.main(["compose", "split", str(film), str(picture), "--out", str(split), "--seconds", "1", "--size", "360x640", "--ratio", "0.4"]) == 0
    capsys.readouterr()
    for p, evidence in ((pip, ""), (split, "synthetic")):
        info = probe(p)
        assert (info["width"], info["height"], info["frames"], info["fps"], info["channels"]) == (360, 640, 24, "24/1", 0) and compose.evidence(p) == evidence
    assert tl([cut("a", 0, 23, split)], 24).source_errors() == []
    assert cli.main(["compose", "split", str(film), str(short), "--out", str(tmp_path / "x.mp4"), "--seconds", "1", "--size", "360x640"]) == 1  # never held
    assert "gives 10 frames" in capsys.readouterr().err and not (tmp_path / "x.mp4").exists()
    split.write_bytes(pip.read_bytes())
    assert compose.evidence(split) == ""  # the note belongs to another file


# ---------- in the pipeline ----------
@needs_ffmpeg
@needs_font
def test_a_dissolve_lengthens_only_the_clip_before_it(tmp_path, make_video):
    picture = tmp_path / "p.png"
    write_image(picture, moving(1, W, H)[0])
    compose.compose("split", make_video(moving(30, W, H)), picture, tmp_path / "s.mp4", seconds=1, width=W, height=H)
    b = json.loads((ROOT / "framecraft/pipeline/demo_brief.json").read_text(encoding="utf-8")) | {"width": W, "height": H, "look": {"lut": "mono", "grain": 1.0}}
    b["shots"][1] = {"picture": "p", "cause": "c", "seconds": 1, "source": str(tmp_path / "s.mp4"), "card": "Split", "card_size": 0.1}
    old = Autopilot(Brief.model_validate(b), tmp_path / "old")
    b["shots"][1]["transition"] = {"kind": "dissolve", "frames": 6}
    new = Autopilot(Brief.model_validate(b), tmp_path / "new")
    for p in (old, new):
        p.resolve()
        p.route()
    assert old.frames == new.frames and old.total == new.total and new.handles == {"shot-02": 6}
    assert {k for k in new.jobs if new.jobs[k] != old.jobs[k]} == {"shot-02"} and new.jobs["shot-02"].num_frames == old.jobs["shot-02"].num_frames + 6
    r = new.run()
    films = [s for s in r["stages"] if s["name"] == "quality gates"][0]["films"]["A"]
    assert films["technical"]["frames"] == new.total and films["opening"]["black"] == [] and films["technical"]["flash"]["fails"] == [], films["fails"]
    record = {a.asset_id: a for a in new.provenance().assets}
    assert record["shot-03"].motion_evidence == "synthetic" and record["shot-03"].sha256 == sha256_file(tmp_path / "s.mp4")
    assert "motion_evidence" not in record["hook-a"].model_dump()


@pytest.mark.parametrize("folder", TEMPLATES, ids=lambda p: p.name)
def test_templates_are_six_seconds_offline_and_use_the_new_look(folder):
    b = Brief.model_validate_json((folder / "brief.json").read_bytes())
    assert [sum(s.seconds for s in (h, *b.shots)) for h in b.hooks] == [6.0] * len(b.hooks) and b.look and any(s.transition for s in b.shots)
    assert {s.kind for s in (*b.hooks, *b.shots)} == {"fx"} and not any(s.stock_query for s in b.shots)
    for v in b.voiceover.segments if b.voiceover else ():
        assert v.provider == "silent" or (ROOT / v.audio_path.path).is_file()
    if folder.name == "podcast_clip":
        text = (folder / "README.md").read_text(encoding="utf-8")
        assert "CC0" in text and "Flite" in text and {a.license_id for a in b.assets} == {"CC0-1.0"} and len(b.assets) == 3


def test_templates_are_the_three_of_the_readme():
    assert [p.name for p in TEMPLATES] == ["data_shock", "podcast_clip", "tech_kinetic"]
