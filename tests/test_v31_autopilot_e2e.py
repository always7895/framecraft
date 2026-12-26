"""Wave 2A end-to-end tests for ReelForge v3.1.0 Autopilot integration."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from test_assembler import needs_font
from test_autopilot import brief
from test_schema_versions import unknown_to_v1_3

from reelforge import cli, vram
from reelforge.backends.base import JobSpec, Quiet, RenderBackend, RenderResult
from reelforge.backends.registry import BACKENDS, Backend
from reelforge.media import audio_seconds, sha256_file, write_image
from reelforge.pipeline import autopilot
from reelforge.pipeline.autopilot import ENGINES, Autopilot, Brief, BriefShot, from_demo
from reelforge.pipeline.report import ErrorCode, Report, Status
from reelforge.post.master_assembler import BrandOverlay
from reelforge.schema.drama_bible import Character, Product

CORE_STYLES = (
    "blockbuster",
    "commercial_ad",
    "motion_2d",
    "cgi_3d",
    "anime_cel",
    "stick_whiteboard",
    "fresh_pastel",
)


# ---------- 1. Schema invariants & ENGINES sync ----------
def test_schema_invariants_and_engines_sync():
    assert "swarmui" in ENGINES["video"]
    assert "canvas2d" in ENGINES["fx"]
    for cls in (Brief, BriefShot):
        assert issubclass(cls, Quiet)
        assert all(cls.model_fields[k].default_factory is None and not cls.model_fields[k].is_required() for k in cls.NEW)

    plain = from_demo("")
    assert plain.style == "" and unknown_to_v1_3(plain) == set()
    assert "keyframe" in plain.shots[0].asset_ids()

    # native_size aligns grid-constrained video models when s.job omits width/height
    b = brief(width=540, height=960, shots=[
        {"picture": "Ocean wave", "cause": "Wind", "seconds": 1.5, "kind": "video", "engine": "colab"},
        {"picture": "Explicit", "cause": "Wind", "seconds": 1.5, "kind": "video", "engine": "colab", "job": {"width": 720, "height": 1280}},
    ])
    pilot = Autopilot(b, Path("out/unused"))
    pilot.resolve()
    j_auto = pilot.job("shot-02", "colab")
    j_explicit = pilot.job("shot-03", "colab")
    assert (j_auto.width, j_auto.height) == (528, 960)  # 540 aligned down to Wan grid=16
    assert (j_explicit.width, j_explicit.height) == (720, 1280)


# ---------- 2. All 7 core StylePacks run offline on CPU to Status.HOLD ----------
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("style_id", CORE_STYLES)
def test_all_seven_core_styles_run_offline_to_hold(style_id, tmp_path):
    b = from_demo(style_id)
    out = tmp_path / style_id
    r = Autopilot(b, out).run()
    assert r["status"] == Status.HOLD, (style_id, r["stages"][-1])
    assert r["error_code"] == ErrorCode.NONE
    # report.json stays valid under Report schema and records render_fidelity
    rep = Report.model_validate_json((out / "report.json").read_bytes())
    assert rep.status == Status.HOLD
    assert r["stages"][0]["style"] == style_id
    assert r["stages"][0]["render_fidelity"] in ("native_cpu", "asset_driven_cpu", "animatic_preview")
    assert (out / "film_A.mp4").is_file() and (out / "foley_A.wav").is_file()


@needs_ffmpeg
@needs_font
def test_cli_demo_style_flag(tmp_path):
    out = tmp_path / "cli_style"
    assert cli.main(["autopilot", "--demo", "--style", "motion_2d", "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert rep["status"] == "HOLD" and rep["stages"][0]["style"] == "motion_2d"
    with pytest.raises(SystemExit):
        cli.main(["autopilot", "--template", "Title", "--style", "motion_2d", "--out", str(tmp_path / "bad")])


# ---------- 3. Multi-speaker same-shot dialogue + Character.look + overflow rejection ----------
@needs_ffmpeg
@needs_font
def test_multispeaker_same_shot_and_character_look_and_overflow(tmp_path):
    chars = (
        Character(id="alice", name="Dr. Lin", look="silver glasses and white linen coat", voice="af_bella"),
        Character(id="bob", name="Ken", look="navy jacket with notebook", voice="am_adam"),
    )
    b = brief(
        characters=[c.model_dump() for c in chars],
        shots=[
            {"picture": "Two hosts examine a prism", "cause": "Prism rotates slowly", "seconds": 3.5, "params": {"effect": "caustics"}, "characters": ["alice", "bob"]},
            {"picture": "Ribbons drift", "cause": "Current moves", "seconds": 1.5, "params": {"effect": "ribbons"}},
        ],
        voiceover={
            "segments": [
                {"id": "line1", "text": "Light splits.", "shot_id": "shot-02", "provider": "silent", "speaker": "alice"},
                {"id": "line2", "text": "Into colors.", "shot_id": "shot-02", "provider": "silent", "speaker": "bob"},
            ],
        },
    )
    out = tmp_path / "dialogue"
    pilot = Autopilot(b, out)
    r = pilot.run()
    assert r["status"] == Status.HOLD, r["stages"][-1]
    # Character.look was injected into JobSpec.prompt
    assert "Dr. Lin: silver glasses and white linen coat." in pilot.jobs["shot-02"].prompt
    assert "Ken: navy jacket with notebook." in pilot.jobs["shot-02"].prompt
    # Packed segments sit strictly sequentially inside shot-02 (2.0..5.5s) with >= 0.12s gap
    v_times = pilot.timing["A"].voice
    assert [v.id for v in v_times] == ["line1", "line2"]
    assert v_times[1].start_s - v_times[0].end_s >= 0.119
    assert pilot.card_ends["A"]["line1"] < v_times[1].start_s

    # Overflowing multi-speaker dialogue fails in Stage 0 BEFORE Stage 3 ever runs
    over = brief(
        characters=[c.model_dump() for c in chars],
        shots=[{"picture": "Quick shot", "cause": "Moves", "seconds": 1.0, "params": {"effect": "caustics"}}],
        voiceover={
            "segments": [
                {"id": "l1", "text": "This first line is far too long for half a second.", "shot_id": "shot-02", "provider": "silent", "speaker": "alice"},
                {"id": "l2", "text": "And this second line overflows even more.", "shot_id": "shot-02", "provider": "silent", "speaker": "bob"},
            ],
        },
    )
    r_over = Autopilot(over, tmp_path / "overflow").run()
    assert r_over["status"] == Status.FAIL and r_over["error_code"] == ErrorCode.AUDIO_LENGTH and len(r_over["stages"]) == 1


# ---------- 4. 2-Stage T2I -> I2V (keyframe_engine) with DAG, SHA-256 re-lock, VRAM release & provenance ----------
@needs_ffmpeg
@needs_font
def test_two_stage_t2i_to_i2v_keyframe_pipeline(tmp_path, make_video, monkeypatch):
    rendered_vid = make_video(moving(36, 540, 960), fps=24)
    seen_i2v_frames: list[tuple[str, str]] = []
    vram_releases: list[int] = []

    class FakeT2I(RenderBackend):
        name = "fake_t2i"
        kinds = frozenset({"image"})

        def __init__(self, out_dir: Path, **kw):
            self.out_dir = Path(out_dir)

        def plan(self, job: JobSpec) -> RenderResult:
            return RenderResult(job_id=job.id, backend=self.name, status="planned")

        def submit(self, job: JobSpec) -> RenderResult:
            out_png = self.out_dir / f"{job.id}.png"
            img = np.full((job.height, job.width, 3), (40, 120, 200), dtype=np.uint8)
            write_image(out_png, img)
            return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out_png,))

        def rights(self, job: JobSpec) -> dict[str, str]:
            return {"commercial_use": "allowed", "license_id": "Apache-2.0", "model": "fake-flux"}

    class FakeI2V(RenderBackend):
        name = "fake_i2v"
        kinds = frozenset({"video"})

        def __init__(self, out_dir: Path, **kw):
            self.out_dir = Path(out_dir)

        def plan(self, job: JobSpec) -> RenderResult:
            return RenderResult(job_id=job.id, backend=self.name, status="planned")

        def submit(self, job: JobSpec) -> RenderResult:
            assert job.frames is not None and job.frames.start.is_file()
            real_sha = sha256_file(job.frames.start)
            assert job.frames.start_sha256 == real_sha  # MUST be re-locked with real PNG hash!
            seen_i2v_frames.append((job.id, real_sha))
            out_mp4 = self.out_dir / f"{job.id}.mp4"
            out_mp4.write_bytes(rendered_vid.read_bytes())
            return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out_mp4,))

        def rights(self, job: JobSpec) -> dict[str, str]:
            return {"commercial_use": "allowed", "license_id": "Apache-2.0", "model": "fake-wan"}

    monkeypatch.setitem(BACKENDS, "fake_t2i", Backend("procedural", FakeT2I, "cloud", "none", lane="cloud_t2i", free=False, commercial_use="allowed"))
    monkeypatch.setitem(BACKENDS, "fake_i2v", Backend("procedural", FakeI2V, "cloud", "none", lane="cloud_i2v", free=False, commercial_use="allowed"))

    b = brief(shots=[
        {"picture": "A glass wave curls", "cause": "Light refracts", "seconds": 1.5, "kind": "video", "engine": "fake_i2v", "keyframe_engine": "fake_t2i"},
        {"picture": "Ribbons drift", "cause": "Current moves", "seconds": 1.25, "params": {"effect": "ribbons"}},
    ])
    out = tmp_path / "t2i_i2v"

    # Without --submit: Stage 0 & 2 succeed (DAG includes shot-02-keyframe -> shot-02), Stage 3a returns WAITING for keyframe
    pilot_wait = Autopilot(b, out, submit=False)
    r_wait = pilot_wait.run()
    assert r_wait["status"] == Status.WAITING and r_wait["error_code"] == ErrorCode.CLIP_MISSING
    assert "shot-02-keyframe" in r_wait["stages"][-1]["waiting"]
    assert "shot-02-keyframe" in pilot_wait.start and pilot_wait.start["shot-02"] >= pilot_wait.start["shot-02-keyframe"]

    # With --submit: Phase 3a generates PNG, Phase 3b re-locks real SHA-256 and submits I2V, provenance links keyframe -> clip
    pilot_go = Autopilot(b, out, submit=True)
    r_go = pilot_go.run()
    assert r_go["status"] == Status.HOLD, r_go["stages"][-1]
    assert len(seen_i2v_frames) == 1 and seen_i2v_frames[0][0] == "shot-02"
    prov = {a["asset_id"]: a for a in json.loads((out / "provenance.json").read_text(encoding="utf-8"))["assets"]}
    assert "shot-02-keyframe" in prov and prov["shot-02-keyframe"]["role"] == "keyframe"
    assert "shot-02-keyframe" in prov["shot-02"]["parents"]

    # Verify local GPU lock blocks local-GPU keyframe_engine in Stage 0
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    b_local_kf = brief(shots=[{"picture": "Test", "cause": "Moves", "seconds": 1.5, "kind": "video", "engine": "fake_i2v", "keyframe_engine": "comfy_local"}])
    r_blk = Autopilot(b_local_kf, tmp_path / "blocked_kf").run()
    assert r_blk["status"] == Status.FAIL and "local GPU is disabled" in r_blk["stages"][-1]["detail"]

    # Verify vram.release_local_gpu() fires ONCE when crossing local GPU engines between Phase 3a and 3b (mocked, zero real GPU)
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    monkeypatch.setattr(vram, "release_local_gpu", lambda: vram_releases.append(1) or {})
    monkeypatch.setitem(BACKENDS, "comfy_local", Backend("procedural", FakeT2I, "local", "none", lane="local_gpu", free=False, commercial_use="allowed"))
    monkeypatch.setitem(BACKENDS, "diffusers_local", Backend("procedural", FakeI2V, "local", "none", lane="local_gpu", free=False, commercial_use="allowed"))
    b_cross = brief(shots=[{"picture": "Cross GPU", "cause": "Moves", "seconds": 1.5, "kind": "video", "engine": "diffusers_local", "keyframe_engine": "comfy_local"}])
    (tmp_path / "cross_gpu").mkdir(parents=True, exist_ok=True)
    pilot_cross = Autopilot(b_cross, tmp_path / "cross_gpu", submit=True)
    pilot_cross.resolve()
    pilot_cross.route()
    pilot_cross.storyboard()
    pilot_cross.plan()
    res_cross = pilot_cross.render()
    assert res_cross["status"] == Status.PASS and len(vram_releases) >= 1


# ---------- 5. Products, BrandOverlay, Foley, BGM loop prepare_bed, and Smart Cover ----------
@needs_ffmpeg
@needs_font
def test_products_brand_foley_bgm_loop_and_smart_cover(tmp_path, monkeypatch):
    # Short 1.04s BGM (with 40ms loop crossfade -> exact 1.0s beat period) looped cleanly via prepare_bed to 5.0s
    from reelforge.post.audio_master import score
    bgm = score([0], 25, 24, tmp_path / "short_bgm.wav", seed=0)
    prod = Product(id="bottle", name="Amber Glass Flask", approved_text=("Amber Glass",))
    b = brief(
        suite="commercial_brand",
        products=[prod.model_dump()],
        brand=BrandOverlay(watermark_text="RF", end_card_title="Amber Glass", end_card_frames=12).model_dump(),
        audio={"path": str(bgm), "asset_id": "bgm-loop"},
        audio_loop=True,
        assets=[{"asset_id": "bgm-loop", "commercial_use": "allowed"}],
        foley=[{"kind": "camera_shutter", "at_s": 0.1, "seconds": 0.35, "shot_id": "shot-02"}],
        shots=[
            {"picture": "Flask on stone", "cause": "Light sweeps across glass", "seconds": 1.0, "params": {"effect": "caustics"}, "product": "bottle", "card": "Amber Glass"},
            {"picture": "Ribbons drift", "cause": "Current moves", "seconds": 2.0, "params": {"effect": "ribbons"}},
        ],
    )
    out = tmp_path / "brand_run"
    pilot = Autopilot(b, out)
    r = pilot.run()
    assert r["status"] == Status.HOLD, r["stages"][-1]
    assert "Product: Amber Glass Flask." in pilot.jobs["shot-02"].prompt
    assert (out / "bed_A.wav").is_file() and abs(audio_seconds(out / "bed_A.wav") - pilot.total / pilot.b.fps) < 0.01
    assert (out / "foley_A.wav").is_file()
    tl_json = json.loads((out / "film_A.timeline.json").read_text(encoding="utf-8"))
    assert tl_json["brand"]["watermark_text"] == "RF"

    # Unapproved product card text fails Stage 7 rules via check_series()
    bad_prod = b.model_copy(update={"shots": (b.shots[0].model_copy(update={"card": "Unapproved slogan"}), *b.shots[1:])})
    r_bad = Autopilot(bad_prod, tmp_path / "bad_prod").run()
    assert r_bad["status"] == Status.FAIL and r_bad["error_code"] == ErrorCode.RULES and "CARD_TEXT" in r_bad["stages"][-1]["detail"]

    # Smart cover_mode invokes cover_picker.pick() and forwards picked cover_s to publish_all()
    seen_cover_s: list[float] = []
    orig_pub = autopilot.publish_all

    def spy_publish(film, meta, *a, **kw):
        seen_cover_s.append(meta.cover_s)
        return orig_pub(film, meta, *a, **kw)

    monkeypatch.setattr(autopilot, "publish_all", spy_publish)
    # Attach cover_mode="smart" (whether or not Wave 2B has added it to Meta yet)
    meta_smart = pilot.b.meta
    if not hasattr(meta_smart, "cover_mode"):
        class _SmartMeta:
            def __init__(self, inner):
                self._inner = inner
                self.cover_mode = "smart"

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def model_copy(self, update=None):
                return self._inner.model_copy(update=update)

        pilot.b = pilot.b.model_copy(update={})
        object.__setattr__(pilot.b, "meta", _SmartMeta(meta_smart))
    else:
        pilot.b = pilot.b.model_copy(update={"meta": meta_smart.model_copy(update={"cover_mode": "smart"})})

    from reelforge.post import cover_picker
    pick_calls: list[int] = []
    monkeypatch.setattr(cover_picker, "pick", lambda film, info, count=1: (pick_calls.append(1) or [{"frame": 42, "at_s": 1.75, "score": 0.99}], {}))
    pilot.package(autopilot.Provenance.model_validate_json((out / "provenance.json").read_bytes()))
    assert seen_cover_s == [1.75] and len(pick_calls) == 1  # cover_picker.pick() runs ONCE, never twice


@needs_ffmpeg
@needs_font
def test_carbon_fixes_local_gpu_routing_brand_wcag_ass_safe_area_and_clean(tmp_path, monkeypatch):
    from reelforge import clean
    from reelforge.styles import safe_area_for_aspect

    # 1. Under REELFORGE_DISABLE_LOCAL_GPU=1: remote HTTPS custom is ALLOWED, local loopback swarmui is BLOCKED at Stage 0
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    monkeypatch.setenv("REELFORGE_SWARMUI_URL", "http://127.0.0.1:7801")
    for shot_kw in (
        {"picture": "Swarm shot", "cause": "Moves", "seconds": 1.5, "kind": "video", "engine": "swarmui"},
        {"picture": "Swarm kf", "cause": "Moves", "seconds": 1.5, "kind": "video", "engine": "colab", "keyframe_engine": "swarmui"},
    ):
        r_sw = Autopilot(brief(shots=[shot_kw]), tmp_path / "sw_blk").run()
        assert r_sw["status"] == Status.FAIL and "local GPU is disabled" in r_sw["stages"][-1]["detail"]

    wf = tmp_path / "wf.json"
    wf.write_text(json.dumps({"1": {"class_type": "CLIPTextEncode", "inputs": {"text": ""}},
                              "2": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "out"}}}), encoding="utf-8")
    monkeypatch.setenv("REELFORGE_COMFY_URL", "https://comfy.example.com")
    p_custom = Autopilot(brief(shots=[
        {"picture": "Remote custom", "cause": "Moves", "seconds": 1.5, "kind": "video", "engine": "custom",
         "params": {"workflow": str(wf), "bind": {"prompt": "1.inputs.text"}}},
    ]), tmp_path / "custom_remote")
    p_custom.resolve()
    r_route = p_custom.route()
    assert r_route["status"] == Status.PASS and r_route["engines"]["shot-02"] == "custom"

    # 2. demo_brief + BrandOverlay(end_card_frames=12) passes Stage 6 WCAG >= 4.5 cleanly
    b_brand = from_demo("").model_copy(update={
        "brand": BrandOverlay(watermark_text="RF", end_card_title="Follow Us", end_card_cta="Link in bio", end_card_frames=12),
    })
    out_brand = tmp_path / "demo_brand"
    r_brand = Autopilot(b_brand, out_brand).run()
    assert r_brand["status"] == Status.HOLD, r_brand["stages"][-1]
    contrast_map = r_brand["stages"][7]["films"]["A"]["structure"]["contrast"]
    assert min(v for v in contrast_map.values() if v is not None) >= 4.5

    # 3. Exported .ass subtitles inherit StylePack / Brief safe_area margins
    sa = safe_area_for_aspect(540, 960)
    b_vo = brief(
        safe_area=sa.model_dump(),
        voiceover={"segments": [{"id": "v1", "text": "Light moves.", "shot_id": "hook-a", "provider": "silent"}]},
    )
    out_vo = tmp_path / "vo_sa"
    p_vo = Autopilot(b_vo, out_vo)
    p_vo.resolve()
    ass_text = (out_vo / "subtitles_A.ass").read_text(encoding="utf-8")
    style_line = next(line for line in ass_text.splitlines() if line.startswith("Style: "))
    parts = style_line.split(",")
    assert (int(parts[19]), int(parts[20]), int(parts[21])) == (round(540 * sa.left), round(540 * sa.right), round(960 * sa.bottom))

    # 4. clean removes intermediate bed_A.wav / bed_foley_A.wav while KEEPING foley_A.wav
    proj = tmp_path / "clean_proj"
    proj.mkdir()
    (proj / "brief.json").write_text("{}", encoding="utf-8")
    (proj / "report.json").write_text(json.dumps({"status": "HOLD"}), encoding="utf-8")
    for fname in ("bed_A.wav", "bed_foley_A.wav", "foley_A.wav", "score_A.wav"):
        (proj / fname).write_bytes(b"RIFF0000")
    found_names = {item.path.name for item in clean.find(proj, categories=("cache",), days=0)}
    assert {"bed_A.wav", "bed_foley_A.wav", "score_A.wav"} <= found_names
    assert "foley_A.wav" not in found_names
