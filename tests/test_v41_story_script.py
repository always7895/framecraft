"""Pure-CPU tests for ReelForge v4.1 Wave 2 Author C (story-taste):
TasteProfile, script2video, 5-archetype ideation/viral_blueprint, P0-D2 pre-cut risers, and AI-cliche/taste linting.
"""
from __future__ import annotations

import json

import privacy_scan as ps
import pytest
from conftest import ROOT
from pydantic import ValidationError

from reelforge.backends.base import Quiet
from reelforge.backends.canvas2d import Canvas2DSpec
from reelforge.crew.ideation import HOOK_ARCHETYPES, TRACK_SPECS, build_viral_hooks, ideate
from reelforge.pipeline.autopilot import Brief, BriefShot
from reelforge.planner.script2video import parse_script, script_to_brief
from reelforge.planner.taste import TasteProfile, load_taste
from reelforge.planner.viral_blueprint import ARCHETYPES, build_viral_blueprint
from reelforge.post.audio_master import ShotFoley
from reelforge.qa.declarative_eval import PRESETS as EVAL_PRESETS
from reelforge.qa.enforced_rules import (
    AI_CLICHE_PATTERNS,
    find_ai_cliches,
    lint_brief,
    lint_prompt,
    lint_with_taste,
)
from reelforge.qa.structure_gate import FORECAST


# ==================== 1. TasteProfile Schema, Normalization & Loader ====================
def test_taste_profile_quiet_new_defaults_and_normalization(tmp_path):
    assert issubclass(TasteProfile, Quiet)
    assert TasteProfile.NEW == set(TasteProfile.model_fields)
    for k in TasteProfile.NEW:
        f = TasteProfile.model_fields[k]
        assert f.default_factory is None and not f.is_required(), k

    # Default instance omits all Quiet.NEW fields cleanly
    default_t = TasteProfile()
    assert default_t.model_dump() == {}

    # Empty {} and "" normalize to None on Optional fields
    norm = TasteProfile.model_validate({
        "name": "brand_alpha",
        "keyword_color": "   ",
        "speaker_colors": {},
        "keywords": ["optics", "optics", "  refraction  ", ""],
        "banned_phrases": ["synergy", "  ", "synergy"],
        "default_style": "vox_documentary",
        "preferred_shot_size": "ECU",
        "preferred_trajectory": "dolly_in",
        "voice_id": "female_tw",
    })
    assert norm.keyword_color is None
    assert norm.speaker_colors is None
    assert norm.keywords == ("optics", "refraction")
    assert norm.banned_phrases == ("synergy",)

    # YAML and JSON loading via load_taste()
    yaml_path = tmp_path / "taste.yaml"
    yaml_path.write_text(
        "name: editorial_studio\n"
        "target_cpm: 22.0\n"
        "default_style: noir_mystery\n"
        "default_aspect: '16:9'\n"
        "keyword_color: '#7DF9FF'\n"
        "keywords:\n  - refraction\n  - prism\n"
        "banned_phrases:\n  - revolutionary\n  - 顛覆想像\n"
        "speaker_colors:\n  Host: '#7DF9FF'\n  Guest: '#FFD166'\n"
        "preferred_shot_size: CU\n"
        "preferred_trajectory: dolly_in\n"
        "voice_id: female_tw\n",
        encoding="utf-8",
    )
    loaded_yaml = load_taste(yaml_path)
    assert loaded_yaml.name == "editorial_studio"
    assert loaded_yaml.default_style == "noir_mystery"
    assert loaded_yaml.default_aspect == "16:9"
    assert loaded_yaml.speaker_colors == {"Host": "#7DF9FF", "Guest": "#FFD166"}

    json_path = tmp_path / "taste.json"
    json_path.write_text(json.dumps(loaded_yaml.model_dump(mode="json")), encoding="utf-8")
    assert load_taste(json_path) == loaded_yaml


def test_taste_profile_rejects_bad_values_and_raw_secrets(tmp_path):
    with pytest.raises(ValidationError):
        TasteProfile(keyword_color="not-hex")
    with pytest.raises(ValidationError):
        TasteProfile(speaker_colors={"Host": "blue"})
    with pytest.raises(ValidationError):
        TasteProfile(default_style="nonexistent_style")
    with pytest.raises(ValidationError):
        TasteProfile(preferred_shot_size="INVALID")
    with pytest.raises(ValidationError):
        TasteProfile(preferred_trajectory="teleport")
    with pytest.raises(ValidationError):
        TasteProfile(voice_id="-bad-flag")

    # Reject raw secret prefixes (assembled dynamically so privacy_scan stays at 0 findings)
    secret_samples = [
        "sk" + "-0123456789abcdef",
        "ghp" + "_0123456789abcdef",
        "AIza" + "SyFakeTestKey1234",
        "hf" + "_0123456789abcdef12",
    ]
    for i, token in enumerate(secret_samples):
        p = tmp_path / f"bad_secret_{i}.yaml"
        p.write_text(f"name: leaked\nvoice_id: {token}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="secret"):
            load_taste(p)


# ==================== 2. script2video: Parsers, Pacing, Re-Hook, J/L-Cut & Foley ====================
def test_script2video_markdown_two_column_and_multicolumn_with_taste_and_jl_cut(tmp_path):
    md_script = (
        "| Visual | Voiceover | Speaker | Seconds | Camera |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| Macro glass fiber bending red laser beam | Most people think optical fiber uses mirrors. | Host | 2.5 | ECU dolly_in 85mm |\n"
        "| Cross-section index boundary diagram | In reality, total internal reflection traps the beam. | Guest | 3.5 | MS truck_right 35mm |\n"
        "| Split test comparing glass core vs cladding | Watch the exact critical angle shift under load. | Host | 4.0 | CU rack_focus 50mm |\n"
        "| Field subsea cable spool in daylight | Undersea links carry light across oceans cleanly. | Guest | 3.0 | WS orbit 28mm |\n"
        "| Clean studio summary frame with glowing strand | One boundary angle keeps global data moving. | Host | 2.5 | MCU dolly_out 35mm |\n"
    )
    scenes = parse_script(md_script)
    assert len(scenes) == 5
    assert scenes[0]["speaker"] == "Host" and scenes[1]["speaker"] == "Guest"
    assert scenes[0]["seconds"] == 2.5

    taste = TasteProfile(
        name="science_lab",
        banned_phrases=("In reality,",),
        keywords=("reflection", "angle"),
        keyword_color="#7DF9FF",
        speaker_colors={"Host": "#7DF9FF", "Guest": "#FFD166"},
        voice_id="af_bella",
    )
    brief = script_to_brief(
        md_script,
        title="How Optical Fibers Trap Light",
        style="vox_documentary",
        aspect="9:16",
        pacing="accelerating",
        taste=taste,
        voice_provider="silent",
        include_rehook=True,
        j_cut_s=0.25,
        l_cut_s=0.1,
    )
    assert isinstance(brief, Brief)
    assert brief.style == "vox_documentary"
    assert len(brief.hooks) == 2 and len(brief.shots) == 4

    # Banned phrase stripped cleanly from voiceover
    assert brief.voiceover is not None
    all_vo = " ".join(s.text for s in brief.voiceover.segments)
    assert "In reality," not in all_vo

    # J-Cut (pre_lap_s) on body segments, L-Cut (tail_over_s) on non-final segments
    hook_segs = [s for s in brief.voiceover.segments if s.shot_id in ("hook-a", "hook-b")]
    body_segs = [s for s in brief.voiceover.segments if s.shot_id not in ("hook-a", "hook-b")]
    assert hook_segs and all(s.pre_lap_s == 0.0 and s.tail_over_s == 0.1 for s in hook_segs)
    assert body_segs and all(s.pre_lap_s == 0.25 for s in body_segs)
    assert body_segs[-1].tail_over_s == 0.0
    assert all(s.voice == "af_bella" for s in brief.voiceover.segments)
    assert {s.speaker for s in brief.voiceover.segments} == {"Host", "Guest"}

    # Taste caption overrides applied
    assert brief.voiceover.captions is not None
    assert brief.voiceover.captions.keywords == ("reflection", "angle")
    assert brief.voiceover.captions.keyword_color == "#7DF9FF"
    assert brief.voiceover.captions.speaker_colors == {"Host": "#7DF9FF", "Guest": "#FFD166"}

    # CameraGrammar attached on BriefShot.camera_spec & valid Canvas2DSpec params
    if "camera_spec" in BriefShot.model_fields:
        specs = [s.camera_spec for s in (brief.hooks[0], *brief.shots)]
        assert all(sp is not None for sp in specs)
        assert specs[0].shot_size == "ECU" and specs[0].focal_mm == 85
    for s in (*brief.hooks, *brief.shots):
        Canvas2DSpec(**s.params)

    # Opening hook_grab at at_s=0.0 + every riser strictly align="end_at_cut"
    foley = brief.foley
    assert any(c.kind == "hook_grab" and c.at_s == 0.0 and c.shot_id == "hook-a" for c in foley)
    assert any(c.kind == "hook_grab" and c.at_s == 0.0 and c.shot_id == "hook-b" for c in foley)
    risers = [c for c in foley if c.kind in ("riser_hit", "cinematic_riser")]
    assert risers and all(c.align == "end_at_cut" for c in risers)

    # 12s+ mid-roll Re-Hook beat present
    assert any("look closer" in s.card.lower() for s in brief.shots)

    # Lint passes with 0 fails and 0 AI-cliche warnings
    bp = tmp_path / "script_brief.json"
    bp.write_text(brief.model_dump_json(), encoding="utf-8")
    lint_res = lint_brief(bp)
    assert lint_res["verdict"] == "PASS", lint_res
    assert not any("AI_CLICHE_PHRASE" in w for w in lint_res["warnings"])


def test_script2video_dialogue_json_and_pacing_curves(tmp_path):
    # (b) CJK Speaker: line dialogue with full-width colon
    dialogue_cjk = (
        "主持人：你有沒有想過光纖其實不是靠鏡子反射？\n"
        "來賓：折射率差形成全反射，把光鎖在纖芯裡。\n"
        "主持人：只要彎曲半徑超過臨界角，訊號就會穩定前進。\n"
        "來賓：這也是海底電纜能跨越整個太平洋的原因。\n"
        "主持人：下次看到玻璃纖維，就能立刻想起這個邊界原理。\n"
    )
    b_acc = script_to_brief(dialogue_cjk, style="podcast_split", pacing="accelerating", voice_provider="silent")
    b_wave = script_to_brief(dialogue_cjk, style="podcast_split", pacing="wave_pulse", voice_provider="silent")
    assert b_acc.style == "podcast_split" and b_wave.style == "podcast_split"
    assert len(b_acc.shots) == 4 and len(b_wave.shots) == 4
    # Leading cliche stripped from generated voiceover
    assert not any("你有沒有想過" in seg.text for seg in b_acc.voiceover.segments)
    # Mid-roll CJK Re-Hook on >= 12s film
    total_s = b_acc.hooks[0].seconds + sum(s.seconds for s in b_acc.shots)
    if total_s >= 12.0:
        assert any("關鍵轉折" in s.card for s in b_acc.shots)

    # Pure visual script (no voiceover floor) clearly distinguishes accelerating vs wave_pulse curves
    scenes_json = json.dumps([
        {"visual": "Macro ice crystal refracting blue dawn light"},
        {"visual": "Medium tracking frame along glacier crevasse ridge"},
        {"visual": "Close cutaway showing compressed air-free ice layers"},
        {"visual": "Wide overhead arc across glacial meltwater channel"},
        {"visual": "Low-angle pull-back framing translucent blue wall"},
    ])
    json_path = tmp_path / "scenes.json"
    json_path.write_text(scenes_json, encoding="utf-8")
    j_acc = script_to_brief(json_path, style="kinetic_editorial", pacing="accelerating")
    j_wave = script_to_brief(json_path, style="kinetic_editorial", pacing="wave_pulse")

    acc_body = [s.seconds for s in j_acc.shots]
    assert acc_body[0] > acc_body[-1]  # accelerating shortens shots toward climax
    wave_all = [j_wave.hooks[0].seconds, *[s.seconds for s in j_wave.shots]]
    # wave_pulse alternates short/long beats
    assert wave_all[1] > wave_all[0] and wave_all[1] > wave_all[2] and wave_all[3] > wave_all[2]


# ==================== 3. Ideation & Viral Blueprint: 5 Archetypes, Zero Cliches & P0-D2 ====================
@pytest.mark.parametrize("topic", ["How Optical Fibers Trap Light", "光纖如何鎖住雷射光束"])
@pytest.mark.parametrize("hook_arch", HOOK_ARCHETYPES)
def test_five_hook_archetypes_cjk_and_en_zero_cliches(topic, hook_arch, tmp_path):
    hooks_map = build_viral_hooks(topic)
    assert set(hooks_map) == set(HOOK_ARCHETYPES)
    for arch, (ha, hb) in hooks_map.items():
        assert ha and hb and ha != hb
        assert find_ai_cliches(ha) == [] and find_ai_cliches(hb) == [], (arch, ha, hb)

    pack = ideate(topic, track="explainer_edu", style="vox_documentary", seconds=24.0, hook_archetype=hook_arch)
    assert pack["hook_strategy"]["archetype"] == hook_arch
    assert pack["forecast"]["status"] == "UNVERIFIED"
    brief = pack["brief"]

    # Differentiated per-shot pictures, causes, and cards (zero repeated templates or 步驟 1..N filler)
    all_shots = [brief["hooks"][0], *brief["shots"]]
    pictures = [s["picture"] for s in all_shots]
    causes = [s["cause"] for s in all_shots]
    cards = [s["card"] for s in all_shots]
    assert len(set(pictures)) == len(pictures)
    assert len(set(causes)) == len(causes)
    assert not any(c.startswith("步驟 ") for c in cards)
    # Mid-roll Re-Hook on 24s film
    assert any(("關鍵轉折" in c or c.startswith("Turn:")) for c in cards[1:])

    bp = tmp_path / f"id_{hook_arch}.json"
    bp.write_text(json.dumps(brief, ensure_ascii=False), encoding="utf-8")
    lint_res = lint_brief(bp)
    assert lint_res["verdict"] == "PASS", lint_res
    assert not any("AI_CLICHE_PHRASE" in w for w in lint_res["warnings"])

    vp = build_viral_blueprint(topic, archetype="problem_twist_proof", seconds=24.0, hook_archetype=hook_arch)
    assert vp["hook_archetype"] == hook_arch
    assert vp["rhythm_audit"]["verdict"] == "PASS"
    assert vp["forecast"]["status"] == "UNVERIFIED"
    vp_shots = [vp["brief"]["hooks"][0], *vp["brief"]["shots"]]
    assert len({s["picture"] for s in vp_shots}) == len(vp_shots)
    assert len({s["cause"] for s in vp_shots}) == len(vp_shots)
    vp_bp = tmp_path / f"vp_{hook_arch}.json"
    vp_bp.write_text(json.dumps(vp["brief"], ensure_ascii=False), encoding="utf-8")
    vp_lint = lint_brief(vp_bp)
    assert vp_lint["verdict"] == "PASS", vp_lint
    assert not any("AI_CLICHE_PHRASE" in w for w in vp_lint["warnings"])


def test_p0_d2_risers_align_end_at_cut_and_opening_hook_grab():
    # Ideation with riser-based styles (blockbuster, noir_mystery) and plain
    for style_id in ("blockbuster", "noir_mystery", "vox_documentary", ""):
        pack = ideate("Why bridges arch under wind", style=style_id, seconds=24.0)
        foley = [ShotFoley.model_validate(c) for c in pack["brief"]["foley"]]
        assert any(c.kind == "hook_grab" and c.at_s == 0.0 and c.shot_id == "hook-a" for c in foley)
        assert any(c.kind == "hook_grab" and c.at_s == 0.0 and c.shot_id == "hook-b" for c in foley)
        risers = [c for c in foley if c.kind in ("cinematic_riser", "riser_hit")]
        assert risers, f"expected pre-cut riser for style={style_id!r}"
        assert all(c.align == "end_at_cut" for c in risers), (style_id, risers)
        # Never place a riser at hook-a/hook-b t=0
        assert all(c.shot_id not in ("hook-a", "hook-b") for c in risers)

    # Viral blueprint with plain & riser-based styles (blockbuster, noir_mystery)
    for style_id in ("", "blockbuster", "noir_mystery"):
        vp = build_viral_blueprint("Cold brew extraction physics", style=style_id, seconds=24.0)
        foley = [ShotFoley.model_validate(c) for c in vp["brief"]["foley"]]
        assert any(c.kind == "hook_grab" and c.at_s == 0.0 and c.shot_id == "hook-a" for c in foley)
        risers = [c for c in foley if c.kind in ("cinematic_riser", "riser_hit")]
        assert risers and all(c.align == "end_at_cut" for c in risers)


def test_ideation_and_viral_blueprint_voice_and_taste_wiring():
    taste = TasteProfile(
        name="clean_doc",
        banned_phrases=("common habits", "常見誤區"),
        keywords=("refraction", "prism"),
        keyword_color="#7DF9FF",
        default_style="vox_documentary",
        voice_id="female_tw",
    )
    id_pack = ideate("How glass bends light", voice_provider="silent", taste=taste, seconds=24.0)
    b = Brief.model_validate(id_pack["brief"])
    assert b.style == "vox_documentary"
    assert b.voiceover is not None
    assert b.voiceover.captions.keywords == ("refraction", "prism")
    assert b.voiceover.captions.keyword_color == "#7DF9FF"
    body_segs = [s for s in b.voiceover.segments if s.shot_id not in ("hook-a", "hook-b")]
    assert body_segs and all(s.pre_lap_s == 0.2 and s.voice == "female_tw" for s in body_segs)
    assert "common habits" not in json.dumps(id_pack["brief"]).lower()

    vp = build_viral_blueprint("光線折射原理", archetype="myth_bust", voice_provider="silent", taste=taste, seconds=24.0)
    vb = Brief.model_validate(vp["brief"])
    assert vb.style == "vox_documentary"
    assert vb.voiceover is not None
    assert vb.voiceover.captions.keywords == ("refraction", "prism")
    assert "常見誤區" not in json.dumps(vp["brief"], ensure_ascii=False)

    # All tracks and archetypes still generate clean differentiated CJK briefs
    for tr in TRACK_SPECS:
        p = ideate("深海光纜如何傳輸訊號", track=tr, seconds=24.0)
        shots = [p["brief"]["hooks"][0], *p["brief"]["shots"]]
        assert len({s["picture"] for s in shots}) == len(shots)
    for arch in ARCHETYPES:
        p = build_viral_blueprint("手沖咖啡萃取原理", archetype=arch, seconds=24.0)
        assert p["rhythm_audit"]["verdict"] == "PASS"


# ==================== 4. Enforced Rules: AI Cliche WARN & Taste Banned-Phrase FAIL ====================
@pytest.mark.parametrize("cliche", [
    "在這個快節奏的時代，光纖改變了通訊。",
    "你有沒有想過為什麼海水是藍的？",
    "今天我要跟大家分享一個小實驗。",
    "Let's dive in to how glass bends light.",
    "In a world where light moves through glass.",
    "Without further ado, here is the prism.",
])
def test_enforced_rules_ai_cliches_warn_without_failing(cliche):
    assert len(AI_CLICHE_PATTERNS) >= 15
    res = lint_prompt(cliche, cause="Light beam refracts across curved glass boundary")
    assert res["verdict"] == "PASS"
    assert res["fails"] == []
    assert any("AI_CLICHE_PHRASE" in w for w in res["warnings"]), res


def test_lint_with_taste_detects_banned_phrases_and_preserves_invariants(tmp_path):
    taste = TasteProfile(
        name="strict_brand",
        banned_phrases=("cheap plastic", "廉價塑膠", "revolutionary"),
    )
    bad = lint_with_taste("This Revolutionary casing avoids cheap plastic parts.", taste)
    assert bad["verdict"] == "FAIL"
    assert any("TASTE_BANNED_PHRASE" in f for f in bad["fails"])
    assert set(bad["banned_hits"]) == {"cheap plastic", "revolutionary"}

    bad_zh = lint_with_taste("外殼不使用廉價塑膠，在這個快節奏的時代依然耐用。", taste)
    assert bad_zh["verdict"] == "FAIL"
    assert "廉價塑膠" in bad_zh["banned_hits"]
    assert any("AI_CLICHE_PHRASE" in w for w in bad_zh["warnings"])

    clean = lint_with_taste("Machined aluminum shell rests under soft window daylight.", taste)
    assert clean["verdict"] == "PASS" and clean["fails"] == [] and clean["banned_hits"] == []

    # Verify lint_brief emits WARN (not FAIL) when a brief card contains an AI cliche
    b = script_to_brief("Host: Light refracts cleanly.\nGuest: Glass guides every pulse.", style="vox_documentary")
    raw = b.model_dump(mode="json")
    raw["hooks"][0]["card"] = "Let's dive in to fiber optics"
    bp = tmp_path / "cliche_card.json"
    bp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
    res = lint_brief(bp)
    assert res["verdict"] == "PASS"
    assert any("AI_CLICHE_PHRASE" in w for w in res["warnings"])

    # Hard invariants & privacy scan on all Author C files
    assert len(EVAL_PRESETS) == 5
    assert FORECAST["status"] == "UNVERIFIED"
    owned = (
        ROOT / "reelforge/planner/taste.py",
        ROOT / "reelforge/planner/script2video.py",
        ROOT / "reelforge/crew/ideation.py",
        ROOT / "reelforge/planner/viral_blueprint.py",
        ROOT / "reelforge/qa/enforced_rules.py",
        ROOT / "tests/test_v41_story_script.py",
    )
    for path in owned:
        assert ps.scan_text(path.read_text(encoding="utf-8")) == [], f"privacy finding in {path.name}"


# ==================== 5. Red-Team Regressions (MUST-FIX-1a, 3, 4 & POLISH-3) ====================
def test_must_fix_1a_allow_path_str_blocks_host_file_read(tmp_path):
    secret = tmp_path / "outside_secret.txt"
    secret.write_text("TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK", encoding="utf-8")

    # allow_path_str=False MUST treat a file path string strictly as literal script text
    scenes = parse_script(str(secret), allow_path_str=False)
    assert scenes and "TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK" not in json.dumps(scenes)

    brief = script_to_brief(str(secret), style="vox_documentary", allow_path_str=False)
    assert "TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK" not in brief.model_dump_json()

    # Path object still reads intentionally when caller explicitly passes Path
    brief_path = script_to_brief(secret, style="vox_documentary", allow_path_str=False)
    assert "TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK" in brief_path.model_dump_json()


def test_must_fix_3_voiceover_avoids_bottom_card_overlap_in_all_three_planners(tmp_path):
    from reelforge.pipeline.autopilot import Autopilot

    # 1. ideation with voice_provider="silent"
    id_b = Brief.model_validate(ideate("How optical fibers guide light", style="vox_documentary", voice_provider="silent", seconds=24.0)["brief"])
    assert all(s.card_position != "bottom" for s in (*id_b.hooks, *id_b.shots))

    # 2. viral_blueprint with voice_provider="silent"
    vp_b = Brief.model_validate(build_viral_blueprint("Why bridges arch", style="vox_documentary", voice_provider="silent", seconds=24.0)["brief"])
    assert all(s.card_position != "bottom" for s in (*vp_b.hooks, *vp_b.shots))

    # 3. 6-scene script_to_brief with voice_provider="silent"
    md = "\n".join([
        "| Visual | Voiceover |",
        "| --- | --- |",
        "| Macro prism bending white beam | Light bends differently for every wavelength. |",
        "| Architectural cutaway of glass core | A lower-index cladding traps rays inside. |",
        "| Close dial measuring incidence angle | Past the critical angle no beam escapes. |",
        "| Workshop spool of flexible fiber | Thin strands route signals around tight bends. |",
        "| Subsea trunk crossing ocean floor | Undersea cables span thousands of kilometers. |",
        "| Clean horizon summary shot | One refractive rule links the entire planet. |",
    ])
    s_b = script_to_brief(md, style="vox_documentary", voice_provider="silent", j_cut_s=0.5, l_cut_s=0.1)
    assert all(s.card_position != "bottom" for s in (*s_b.hooks, *s_b.shots))

    # Stage 0 resolve() + timeline() must succeed without LOOK_INVALID overlap or AUDIO_LENGTH overflow
    for name, b in (("ideate", id_b), ("viral", vp_b), ("script", s_b)):
        pilot = Autopilot(b, tmp_path / f"ap_{name}")
        pilot.resolve()
        pilot.route()
        for shot_id, path in ((s.id, tmp_path / f"ap_{name}" / f"{s.id}.mp4") for s in (*b.hooks, *b.shots)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"placeholder")
            pilot.media[shot_id] = path
        tl = pilot.timeline("A", tmp_path / f"ap_{name}" / "audio.wav")
        assert tl.total_frames > 0


def test_must_fix_4_and_polish_3_rhythm_cv_short_visuals_and_headerless_pipes(tmp_path):
    from reelforge.qa.visual_rhythm_gate import PRESETS as RHYTHM_PRESETS
    from reelforge.qa.visual_rhythm_gate import check_brief

    # POLISH-3: headerless "Visual | Voiceover" rows split into visual & voiceover cleanly
    headerless = (
        "V1 | First spoken beat explains how refraction locks the light beam inside glass.\n"
        "V2 | Second spoken beat contrasts core refractive index against outer cladding.\n"
        "V3 | Third spoken beat shows subsea fiber routing signals around sharp curves.\n"
        "V4 | Fourth spoken beat resolves the mechanism with one clear boundary rule.\n"
    )
    parsed = parse_script(headerless)
    assert len(parsed) == 4
    assert parsed[0]["visual"] == "V1" and "First spoken beat" in parsed[0]["voiceover"]
    assert "|" not in parsed[0]["voiceover"]

    # MUST-FIX-4: pacing="steady" and voice_provider="silent" with j_cut_s=0.5 both keep CV >= 0.18
    # and distinct concrete subjects so check_brief() passes with 0 monotony/repeat fails!
    for pacing in ("steady", "accelerating", "wave_pulse"):
        b = script_to_brief(
            headerless,
            style="vox_documentary",
            pacing=pacing,
            voice_provider="silent",
            j_cut_s=0.5,
            l_cut_s=0.0,
        )
        bp = tmp_path / f"rhythm_{pacing}.json"
        bp.write_text(b.model_dump_json(), encoding="utf-8")
        res = check_brief(bp, preset="viral_short", policy=RHYTHM_PRESETS["viral_short"].model_copy(update={"max_total_s": 60.0}))
        assert res["verdict"] == "PASS", (pacing, res)
        assert res["rhythm_cv"] >= 0.18, (pacing, res["rhythm_cv"])
        assert res["unique_clusters"] == 4, (pacing, res)


def test_qa_e2e_3_and_4_two_column_markdown_speakers_bold_keywords_and_top_cards():
    md_two_col = (
        "| Visual | Voiceover |\n"
        "| --- | --- |\n"
        "| Solid-state ceramic electrolyte cell closeup | Alice: Why do **solid-state** batteries charge in five minutes? |\n"
        "| Cross-section showing dendrite suppression | Bob: A dense **ceramic** barrier stops lithium needles cold. |\n"
        "| Thermal camera comparing pack heat | Alice: Lower internal **resistance** keeps heat under control. |\n"
        "| Studio packshot on workbench | Bob: That single layer changes **EV** charging forever. |\n"
    )
    parsed = parse_script(md_two_col)
    assert [s["speaker"] for s in parsed] == ["Alice", "Bob", "Alice", "Bob"]
    assert all("**" not in s["voiceover"] and not s["voiceover"].startswith(("Alice:", "Bob:")) for s in parsed)

    brief = script_to_brief(md_two_col, style="podcast_split", voice_provider="silent")
    # QA-E2E-3: all title cards sit at "top" when bottom karaoke captions are enabled (no center/bottom collision)
    assert all(s.card_position == "top" for s in (*brief.hooks, *brief.shots))
    # QA-E2E-4: speakers & **keywords** extracted into Voiceover segments, Captions.keywords & Captions.speaker_colors
    assert brief.voiceover is not None and brief.voiceover.captions is not None
    assert {seg.speaker for seg in brief.voiceover.segments} == {"Alice", "Bob"}
    assert set(brief.voiceover.captions.keywords) >= {"solid-state", "ceramic", "resistance", "EV"}
    assert brief.voiceover.captions.speaker_colors is not None
    assert set(brief.voiceover.captions.speaker_colors) == {"Alice", "Bob"}
    assert all("**" not in s.card for s in (*brief.hooks, *brief.shots))
    assert all("Alice:" not in s.card and "Bob:" not in s.card for s in (*brief.hooks, *brief.shots))


def test_residual_1_voiceover_keeps_rhythm_cv_across_all_tracks_and_archetypes():
    def _cv(durs: list[float]) -> float:
        mean = sum(durs) / len(durs)
        return ((sum((d - mean) ** 2 for d in durs) / len(durs)) ** 0.5) / mean

    # Sweep all 6 tracks x 3 runtimes x EN/ZH with voice_provider="silent" (36 combos)
    for topic in ("How Optical Fibers Trap Light", "光纖如何鎖住雷射光束"):
        for tr in TRACK_SPECS:
            for sec in (16.0, 24.0, 32.0):
                pack = ideate(topic, track=tr, style="vox_documentary", seconds=sec, voice_provider="silent")
                b = pack["brief"]
                durs = [b["hooks"][0]["seconds"], *[s["seconds"] for s in b["shots"]]]
                assert _cv(durs) >= 0.18, (topic, tr, sec, durs)

    # Sweep all 4 archetypes x 3 runtimes x EN/ZH with voice_provider="silent" (24 combos)
    for topic in ("How Optical Fibers Trap Light", "光纖如何鎖住雷射光束"):
        for arch in ARCHETYPES:
            for sec in (16.0, 24.0, 32.0):
                vp = build_viral_blueprint(topic, archetype=arch, style="vox_documentary", seconds=sec, voice_provider="silent")
                b = vp["brief"]
                durs = [b["hooks"][0]["seconds"], *[s["seconds"] for s in b["shots"]]]
                assert _cv(durs) >= 0.18, (topic, arch, sec, durs)
                assert vp["rhythm_audit"]["verdict"] == "PASS", (topic, arch, sec, vp["rhythm_audit"])


def test_residual_2_short_4_shot_script_passes_full_autopilot_sync_and_rhythm(tmp_path):
    from reelforge.pipeline.autopilot import Autopilot
    from reelforge.pipeline.report import Status

    short_script = (
        "V1 | Line one here.\n"
        "V2 | Line two here.\n"
        "V3 | Line three here.\n"
        "V4 | Line four here.\n"
    )
    b = script_to_brief(
        short_script,
        style="vox_documentary",
        pacing="steady",
        j_cut_s=0.5,
        voice_provider="silent",
    )
    # Every body cut shot-02..shot-04 has a crisp start transient AND major cuts retain end_at_cut risers
    body_ids = {s.id for s in b.shots}
    start_ids = {c.shot_id for c in b.foley if c.align == "start" and c.shot_id in body_ids}
    assert start_ids == body_ids
    risers = [c for c in b.foley if c.kind in ("riser_hit", "cinematic_riser")]
    assert risers and all(c.align == "end_at_cut" for c in risers)

    # End-to-end pure-CPU Autopilot run passes Stage 6 rhythm + sync gates cleanly to HOLD
    res = Autopilot(b, tmp_path / "short_sync").run()
    assert res["status"] == Status.HOLD, res["stages"][-1]



