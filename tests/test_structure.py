import json

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from test_assembler import FONT, needs_font

from framecraft import cli
from framecraft.media import decode
from framecraft.post.master_assembler import TARGET_CONTRAST, Card, Cut, Timeline, assemble
from framecraft.qa import structure_gate as vg
from framecraft.qa.declarative_eval import PRESETS, load_suite, run

W, H, FPS = 180, 320, 24
CUTS = [20, 34, 62]


def clicks(frames):
    """Short tone bursts that start on the given frames."""
    gate = "+".join(f"between(t,{f / FPS:.4f},{f / FPS + 0.05:.4f})" for f in frames)
    return f"aevalsrc='0.5*sin(2*PI*900*t)*({gate})':s=48000"


def film(n=90, cuts=CUTS):
    out, edges = [], [0, *cuts, n]
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        shot = moving(b - a, W, H, start=k * 37)
        out += [f[::-1].copy() if k % 2 else f for f in shot]
    return out


@needs_ffmpeg
def test_a_structured_film_is_incomplete_without_text_and_never_forecast(make_video, capsys):
    v = make_video(film(), audio=clicks(CUTS))
    r = vg.run_gate(v)
    assert r["fails"] == [] and r["verdict"] == "INCOMPLETE" and r["unmeasured"] == ["contrast: needs a timeline with cards"]
    assert r["rhythm"]["shots"] == 4 and r["hook"]["density"] > 0.9 and r["hook"]["cuts"] == 2
    assert r["sync"]["score"] == 1 and r["sync"]["chance"] < 0.3
    assert r["forecast"]["status"] == "UNVERIFIED" and r["forecast"]["views"] is None
    assert vg.main([str(v)]) == 0 and "UNVERIFIED" in capsys.readouterr().out


@needs_ffmpeg
def test_each_weakness_is_named(make_video):
    frozen = [film()[0]] * 30 + film(60, [30])
    r = vg.run_gate(make_video(frozen, audio=clicks([10])))
    text = " | ".join(r["fails"])
    for word in ("hook: ", "first motion", "static longer", "sync"):
        assert word in text, (word, text)
    assert r["verdict"] == "FAIL" and r["static"][0][0] == 0
    one = vg.run_gate(make_video(film(48, [])))
    assert any("1 shots" in x for x in one["fails"]) and "sync: no audio" in one["unmeasured"]
    even = vg.run_gate(make_video(film(80, [20, 40, 60]), audio=clicks([20, 40, 60])))
    assert [x for x in even["fails"] if "variation" in x]


def test_dense_sound_earns_no_sync_credit():
    s = vg.sync([10, 30, 50], list(range(0, 60, 4)), 60, 2)
    assert s["score"] == 1 and s["lift"] < 0.05
    assert vg.sync([10, 30], [11, 50], 60, 2)["missed"] == [30]


@needs_ffmpeg
def test_onsets_land_on_the_right_frame(make_video):
    want = [0, 13, 40, 71]
    got = vg.onsets(make_video(moving(90, W, H), audio=clicks(want)), FPS, 90)
    assert len(got) == len(want) and all(abs(a - b) <= 1 for a, b in zip(got, want)), got


def test_cut_detection_ignores_flashes_and_fast_motion():
    gray = np.stack([f[..., 0] for f in film()])
    assert vg.detect_cuts(gray) == CUTS
    flash = np.stack([f[..., 0] for f in moving(40, W, H)]).astype(int)
    flash[20] += 50
    assert vg.detect_cuts(np.clip(flash, 0, 255).astype(np.uint8)) == []


@needs_ffmpeg
@needs_font
def test_three_text_layers_are_measured_on_the_finished_film(make_video, tmp_path):
    src = make_video(film())
    edges = [0, *CUTS, 90]
    cuts = [Cut(id=f"c{i}", first=a, last=b - 1, source=src, trim=a) for i, (a, b) in enumerate(zip(edges, edges[1:]))]
    cards = [Card(text=t, first=2, last=30, position=p, size=0.1) for t, p in (("鉤子", "top"), ("說明", "center"), ("行動", "bottom"))]
    tl = Timeline(width=W, height=H, total_frames=90, cuts=cuts, cards=cards)
    out = tmp_path / "母帶.mp4"
    assemble(tl, out, FONT)
    got = vg.text_contrast(out, tl, FONT)
    assert set(got) == {"top", "center", "bottom"} and all(v >= 4.5 for v in got.values()), got
    bare = vg.text_contrast(src, tl, FONT)  # same timeline, but the cards were never drawn
    assert max(bare.values()) < 4.5
    r = vg.run_gate(src, timeline=tl, font=FONT)
    assert sum(x.startswith("contrast") for x in r["fails"]) == 3 and r["cut_source"] == "timeline"
    with pytest.raises(ValueError, match="does not describe"):
        vg.run_gate(src, timeline=tl.model_copy(update={"fps": 30}))
    assert len(list(decode(out, W, H))) == 90


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("color", ["#FFFFFF", "#F2C14E", "#1A1C1E"])
def test_text_keeps_its_contrast_through_h264(make_video, tmp_path, color):
    """Small text on a bright, busy picture. The loss depends on the font, so the margin must hold on every platform."""
    src = make_video([np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(32, W, H)])
    cards = [Card(text=t, first=2, last=30, position=p, size=0.1, color=color) for t, p in (("鉤子", "top"), ("說明", "center"), ("行動", "bottom"))]
    tl = Timeline(width=W, height=H, total_frames=32, cuts=[Cut(id="a", first=0, last=31, source=src)], cards=cards)
    r = assemble(tl, tmp_path / "m.mp4", FONT)
    assert min(c["contrast"] for c in r["cards"]) >= TARGET_CONTRAST
    got = vg.text_contrast(tmp_path / "m.mp4", tl, FONT)
    assert set(got) == {"top", "center", "bottom"} and min(got.values()) >= 4.5, got


def test_hook_matrix_changes_one_thing_at_a_time(tmp_path, capsys):
    axes = {"visual": ["wave", "glass", "door"], "text": ["門後是什麼", "保證爆紅的門"]}
    rows = vg.hook_matrix(axes)
    assert [r["changed"] for r in rows] == [[], ["visual"], ["visual"], ["text"]]
    assert [bool(r["copy_errors"]) for r in rows] == [False, False, False, True]
    assert all(r["forecast"]["status"] == "UNVERIFIED" for r in rows) and len(vg.hook_matrix(axes, full=True)) == 6
    for bad in ({}, {"a": []}, {"a": ["x", "x"]}, {"a": [str(i) for i in range(99)]}):
        with pytest.raises(ValueError):
            vg.hook_matrix(bad)
    f = tmp_path / "axes.json"
    f.write_text(json.dumps(axes), encoding="utf-8")
    assert vg.main(["--matrix", str(f)]) == 1 and "H03" in capsys.readouterr().out


# ---------- names, locked shots, evidence ----------
def test_old_names_still_work_for_one_version(tmp_path, capsys):
    with pytest.warns(DeprecationWarning, match="structure_gate"):
        import importlib

        import framecraft.qa.viral_retention_gate as old
        importlib.reload(old)
    assert old.RetentionPolicy is vg.StructurePolicy and old.run_gate is vg.run_gate and old.text_contrast is vg.text_contrast
    f = tmp_path / "axes.json"
    f.write_text(json.dumps({"text": ["a", "b"]}), encoding="utf-8")
    assert cli.main(["structure", "--matrix", str(f)]) == 0
    new = capsys.readouterr()
    assert cli.main(["retention", "--matrix", str(f)]) == 0
    got = capsys.readouterr()
    assert got.out == new.out and "deprecated" in got.err and new.err == ""


@needs_ffmpeg
def test_a_slide_shot_is_only_a_warning_and_built_sound_is_no_evidence(make_video):
    frames = film(120, [34, 90])
    frames[34:90] = [frames[34]] * 56
    v = make_video(frames, audio=clicks([34, 90]))

    def gate(**kw):
        cuts = [Cut(id=f"c{i}", first=a, last=b, source=v, trim=a, camera=c) for i, (a, b, c) in enumerate(((0, 33, "moving"), (34, 89, kw.pop("camera")), (90, 119, "moving")))]
        return vg.run_gate(v, timeline=Timeline(width=W, height=H, total_frames=120, cuts=cuts, **kw))

    r = gate(camera="moving")
    assert any("static" in x for x in r["fails"]) and r["sync"]["sync_evidence"] == "measured" and r["warnings"] == []
    r = gate(camera="locked", sync_evidence="by_construction")
    assert r["fails"] == [] and r["sync"]["sync_evidence"] == "by_construction"
    assert "locked shot" in r["warnings"][0] and "by construction" in r["warnings"][1]


# ---------- presets ----------
@pytest.mark.parametrize("name", ["general_creative", "commercial_brand", "short_drama", "documentary", "tech_explainer"])
def test_preset_blocks_every_attack(name):
    suite = load_suite(name)
    r = run(suite)
    assert r["counts"]["FAIL"] == 0, [x for x in r["rows"] if x["status"] == "FAIL"]
    assert r["counts"]["PASS"] >= 20 and suite.mutations
    errors = {x.id for x in suite.rules if x.severity == "error"}
    assert errors == {c.rule for c in suite.cases if c.rule}  # every blocking rule has a red-team case


def test_preset_list_is_complete():
    assert len(PRESETS) == 5
