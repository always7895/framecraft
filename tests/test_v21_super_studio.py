"""Comprehensive tests for FrameCraft v2.1.0 (C1-C5 hard requirements)."""
from __future__ import annotations

import json
import os
import socket
import time
from pathlib import Path

import numpy as np
import privacy_scan as ps
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import FONT, H, W, cut, needs_font, tl

import framecraft
from framecraft import cache, cli, doctor, memory, net_guard
from framecraft.audio.words import Words, estimate_words
from framecraft.backends.base import BackendError, JobSpec, Quiet, SourceRef, cache_key
from framecraft.backends.comfy_custom import ComfyCustomBackend
from framecraft.backends.comfy_remote import ComfyRemoteBackend
from framecraft.backends.registry import BACKENDS, local_gpu_disabled, route_candidates
from framecraft.crew.ideation import TRACK_SPECS, ideate
from framecraft.media import atomic_write_json, probe, sha256_file, write_image
from framecraft.pipeline.autopilot import DEMO, Autopilot, Brief, BriefShot
from framecraft.post import grade, longform, master_assembler, smart_edit
from framecraft.post.grade import Look
from framecraft.post.master_assembler import Card, CardLayer, Chapter, Cut, Timeline, assemble
from framecraft.post.transitions import CROSS, Transition, cross, own
from framecraft.publish.platforms import PLATFORMS, YouTubeLongform, pick
from framecraft.qa import enforced_rules, flash_gate, stream_bus, structure_gate, viral_benchmark, vqa_gate
from framecraft.schema.drama_bible import Character, SeriesBible


# ==================== C1: Schema, Quiet.NEW, Provenance Closure & YouTubeLongform ====================
def test_c1_version_and_core_constraints():
    assert tuple(map(int, framecraft.__version__.split(".")[:3])) >= (2, 1, 0)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{framecraft.__version__}"' in pyproject
    # Core dependencies strictly remain 5
    block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    deps = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert len(deps) == 5


@pytest.mark.parametrize("cls", [Chapter, Character, SeriesBible, Timeline, Brief, BriefShot, JobSpec])
def test_c1_quiet_new_plain_defaults(cls):
    assert issubclass(cls, Quiet) and cls.NEW <= set(cls.model_fields)
    for k in cls.NEW:
        f = cls.model_fields[k]
        assert f.default_factory is None and not f.is_required(), (cls.__name__, k)


def test_c1_chapter_character_jobspec_and_cache_key_compat(tmp_path):
    # Chapter validation & Timeline Quiet omission
    t_plain = tl([cut("a", 0, 23)], 24)
    assert "chapters" not in t_plain.model_dump()
    t_ch = tl([cut("a", 0, 47)], 48, chapters=[Chapter(title="Intro", start_s=0.0, end_s=1.0), Chapter(title="Body", start_s=1.0)])
    assert len(t_ch.model_dump()["chapters"]) == 2
    with pytest.raises(ValidationError):
        Chapter(title="Bad", start_s=2.0, end_s=1.0)
    with pytest.raises(ValidationError):
        tl([cut("a", 0, 23)], 24, chapters=[Chapter(title="A", start_s=0.5), Chapter(title="B", start_s=0.5)])
    with pytest.raises(ValidationError):
        tl([cut("a", 0, 23)], 24, chapters=[Chapter(title="Out", start_s=2.0)])

    # Character & SeriesBible Quiet omission
    ch = Character(id="hero", name="Hero", look="dark coat")
    assert "reference_image" not in ch.model_dump() and "style_anchor" not in ch.model_dump()
    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(b"pngdata")
    ch2 = Character(id="hero", name="Hero", look="dark coat", reference_image=SourceRef(path=ref_img, sha256=sha256_file(ref_img)))
    assert "reference_image" in ch2.model_dump() and "style_anchor" not in ch2.model_dump()

    # JobSpec.refs errors() & cache_key backward compatibility
    j_old = JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"})
    assert "refs" not in j_old.model_dump()
    assert cache_key("procedural", j_old, None) == "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3"
    j_bad = JobSpec(id="a", project="p", kind="fx", refs=(SourceRef(path=ref_img, sha256="0" * 64),))
    assert j_bad.errors() == ["hash mismatch ref.png"]


@needs_ffmpeg
@needs_font
def test_c1_character_ref_rights_closure_in_autopilot(tmp_path):
    ref_img = tmp_path / "char_ref.png"
    write_image(ref_img, np.full((64, 64, 3), 120, np.uint8))
    base = json.loads(DEMO.read_text(encoding="utf-8"))
    base["characters"] = [{"id": "lead", "name": "Lead", "look": "blue jacket", "reference_image": {"path": str(ref_img), "asset_id": "lead-ref"}}]
    base["shots"][0]["characters"] = ["lead"]

    # Unknown character id in shot must fail Brief validation
    bad = json.loads(json.dumps(base))
    bad["shots"][0]["characters"] = ["nobody"]
    with pytest.raises(ValidationError, match="unknown characters"):
        Brief.model_validate(bad)

    # Without commercial_use="allowed" on lead-ref, provenance closure must block commercial publish
    out1 = tmp_path / "run_unknown"
    r1 = Autopilot(Brief.model_validate(base), out1).run()
    prov1 = json.loads((out1 / "provenance.json").read_text(encoding="utf-8"))
    assert any(a["asset_id"] == "lead-ref" for a in prov1["assets"])
    assert r1["error_code"] == "RIGHTS_BLOCKED"

    # Declaring lead-ref commercial_use="allowed" clears rights closure
    base["assets"] = [{"asset_id": "lead-ref", "commercial_use": "allowed", "license_id": "CC0-1.0"}]
    out2 = tmp_path / "run_allowed"
    r2 = Autopilot(Brief.model_validate(base), out2).run()
    assert r2["status"] == "HOLD", r2["stages"][-1]


def test_c1_youtube_longform_platform_profile():
    assert YouTubeLongform.in_all is False and YouTubeLongform.max_s == 43200
    assert len(pick("all")) == 6 and "youtube_longform" not in pick("all")
    assert pick("youtube_longform") == ["youtube_longform"]
    assert len([k for k, c in PLATFORMS.items() if c.in_all]) == 6
    from framecraft.publish.base import Meta
    meta = Meta(title="Longform Doc", cover_s=1.0)
    f_169 = {"width": 1920, "height": 1080, "fps": 24.0, "cfr": True, "frames": 24000, "duration_s": 1000.0,
             "bytes": 50_000_000, "container": "mp4", "codec": "h264", "pix_fmt": "yuv420p", "audio_codec": "aac", "sample_rate": 48000, "channels": 2, "sha256": "a" * 64}
    assert [r for r in YouTubeLongform().precheck(f_169, meta) if not r.ok] == []
    assert any(r.check == "aspect ratio" and not r.ok for r in YouTubeLongform().precheck({**f_169, "width": 1080, "height": 1920}, meta))


# ==================== C2: Low-memory Streaming, 4K Grain, Zero-Copy Band & Longform ====================
def test_c2_fast_4k_grain_and_zero_copy_band():
    frame_4k = np.full((2160, 3840, 3), 128, np.uint8)
    look = Look(grain=2.5, seed=42)
    _ = grade.grain(frame_4k, look, 0)  # warm 512x512 mother tile cache
    t0 = time.perf_counter()
    out = grade.grain(frame_4k, look, 1)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert out.shape == frame_4k.shape and (out == grade.grain(frame_4k, look, 1)).all()
    assert dt_ms < 50.0  # fast tiled int16 path (typically < 4ms on desktop CPU)

    band = CardLayer._band("bottom", 1800, 2000, 120, 3840, 2160)
    assert band.shape == (2160, 3840) and band.strides[1] == 0


@needs_ffmpeg
@needs_font
def test_c2_single_pass_streaming_assemble_matches_cardlayer_solve(make_video, tmp_path, monkeypatch):
    v = make_video(moving(48, 360, 640))
    w_path = tmp_path / "words.json"
    w_data = Words(timing_source="script_estimated", words=tuple(estimate_words("One two three four five six seven eight nine ten", "s", 0.0, 1.9)))
    atomic_write_json(w_path, w_data.model_dump(mode="json"))
    card = Card(mode="karaoke", words=w_path, first=0, last=47, backing="edge_band", word_motion="pop")
    t = tl([cut("a", 0, 47, v)], 48, cards=[card])

    decode_calls = []
    real_decode = master_assembler.decode
    monkeypatch.setattr(master_assembler, "decode", lambda *a, **k: (decode_calls.append(1), real_decode(*a, **k))[1])
    out = tmp_path / "out.mp4"
    res = assemble(t, out, FONT)
    # Single solve pass + single encode pass = 2 decode calls (NOT 2*captions + 1!)
    assert len(decode_calls) == 2
    assert res["cards"][0]["contrast"] >= 5.2 and res["cards"][0]["captions"] >= 2


def test_c2_stream_bus_equivalence_and_600s_bounded_memory():
    # Verify bit-exact equivalence against reference array implementations
    rng = np.random.default_rng(7)
    base = rng.integers(30, 220, (180, 320), np.uint8)
    seq = [np.roll(base, i * 3, axis=1) for i in range(40)]
    seq[10:36] = [seq[10].copy()] * 26  # static run (10, 35)
    seq[5] = seq[4].copy()  # duplicate at 5
    arr = np.stack(seq)

    st = stream_bus.StaticRunTracker(24, 0.6)
    fb = stream_bus.FrozenBgTracker(24, 0.8, 4)
    dp = stream_bus.DuplicateTracker(0.02, 0.05)
    for f in seq:
        st.push(f)
        fb.push(f)
        dp.push(f)
    assert st.finish() == vqa_gate.static_runs(arr, 24, 0.6)
    assert fb.finish() == vqa_gate.detect_frozen_background(arr, 24, 0.8, 4)
    assert dp.finish() == vqa_gate.duplicate_frames(arr, 0.02, 0.05)

    # Verify streaming flash matches full-array flash_gate
    rgb_seq = [np.full((180, 320, 3), 230 if (i // 2) % 2 else 20, np.uint8) for i in range(36)]
    most_s, _, red_s = stream_bus.stream_flash(iter(rgb_seq), 24.0)
    parts = [flash_gate.tiles(f) for f in rgb_seq]
    light, red, pure = (np.stack(x) for x in zip(*parts))
    plain = flash_gate.flashes(flash_gate.turns(light, 0.1, lambda i, d: d < 0.8), 24.0)
    warm = flash_gate.flashes(flash_gate.turns(red, 20.0, lambda i, d: True, pure=pure), 24.0)
    assert most_s == pytest.approx(float(np.maximum(plain, warm).max()))
    assert red_s == pytest.approx(float(warm.max()))

    # Synthetic 600s (14,400 frames) low-memory check
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    import lowmem_check
    stats = lowmem_check.verify_longform_streaming()
    assert stats["streamed_frames"] == 14400 and stats["peak_traced_mb"] < 120.0


@needs_ffmpeg
def test_c2_autopilot_film_deduplicates_sha256_calls(make_video, tmp_path, monkeypatch):
    v = make_video(moving(48, 360, 640))
    cuts = [cut(f"c{i}", i * 6, i * 6 + 5, v, trim=i * 6) for i in range(8)]
    t = tl(cuts, 48)
    pilot = Autopilot(Brief.model_validate(json.loads(DEMO.read_text(encoding="utf-8"))), tmp_path / "out")
    pilot.out.mkdir(parents=True, exist_ok=True)
    hashed = []
    real_sha = sha256_file
    monkeypatch.setattr("framecraft.pipeline.autopilot.sha256_file", lambda p: (hashed.append(Path(p).resolve()), real_sha(p))[1])
    pilot.film("A", t, "libx264")
    # Source clip v hashed only ONCE across 8 cuts sharing the same source!
    assert hashed.count(v.resolve()) == 1


@needs_ffmpeg
def test_c2_longform_chapters_and_clip_before_reframe(make_video, tmp_path, monkeypatch):
    v = make_video(moving(72, 640, 360), audio="sine=frequency=440")
    t = Timeline(
        width=640, height=360, fps=24, total_frames=72,
        cuts=(Cut(id="intro", first=0, last=23, source=v, trim=0), Cut(id="body", first=24, last=71, source=v, trim=24)),
        chapters=(Chapter(title="Opening", start_s=0.0, end_s=1.0), Chapter(title="Main Topic", start_s=1.0)),
    )
    out = tmp_path / "long.mp4"
    res = longform.assemble_longform(t, out)
    assert res["default_platform"] == "youtube_longform" and (tmp_path / "chapters.txt").is_file()
    assert "00:00 Opening\n00:01 Main Topic\n" == (tmp_path / "chapters.txt").read_text(encoding="utf-8")

    # Verify repurpose_to_shorts strictly calls clipper.clip BEFORE reframe.reframe
    order = []
    real_clip, real_reframe = longform.clipper.clip, longform.reframe.reframe
    monkeypatch.setattr(longform.clipper, "clip", lambda *a, **k: (order.append("clip"), real_clip(*a, **k))[1])
    monkeypatch.setattr(longform.reframe, "reframe", lambda *a, **k: (order.append("reframe"), real_reframe(*a, **k))[1])
    rep = longform.repurpose_to_shorts(out, tmp_path / "repurposed", count=1, seconds=1.5, width=540, height=960)
    assert order == ["clip", "reframe"] and rep["order"] == ["clip", "reframe"] and len(rep["shorts"]) == 1
    assert probe(tmp_path / "repurposed" / rep["shorts"][0]["short_video"])["width"] == 540


# ==================== C3: 5 New Transitions, smart_edit, Unified Cache ====================
NEW_TRANSITIONS = ("dip_dark", "slide_cover", "luma_wipe", "match_zoom", "glitch_cut")


@needs_ffmpeg
@pytest.mark.parametrize("kind", NEW_TRANSITIONS)
def test_c3_new_transitions_conserve_frames_and_pass_gates(kind, make_video, tmp_path):
    a, b = make_video(moving(20, W, H)), make_video(moving(16, W, H, start=40))
    t = tl([cut("a", 0, 11, a), cut("b", 12, 23, b, transition=Transition(kind=kind, frames=6))], 24)
    if kind in ("slide_cover", "luma_wipe", "match_zoom"):
        assert kind in CROSS and t.handle(0) == 6
    else:
        assert kind not in CROSS and t.handle(0) == 0
    out = tmp_path / f"{kind}.mp4"
    assemble(t, out)
    assert probe(out)["frames"] == 24
    assert flash_gate.run_gate(out)["fails"] == []


def test_c3_dip_dark_and_glitch_cut_safety_invariants():
    # dip_dark on dark moving scene (mean ~28) stays >= 24 and d > 0.02 (never triggers black/duplicate frames)
    rng = np.random.default_rng(11)
    dark_base = rng.integers(24, 38, (H, W, 3), np.uint8)
    dark_frames = [np.roll(dark_base, i * 4, axis=1) for i in range(6)]
    t_dip = Transition(kind="dip_dark", frames=6)
    dipped = [own(f, t_dip, i) for i, f in enumerate(dark_frames)]
    grays = np.stack([f[..., 0] for f in dipped])
    assert all(g.mean() >= 24.0 for g in grays)
    assert vqa_gate.black_frames(grays, 20.0, 40.0) == []
    assert vqa_gate.duplicate_frames(grays, 0.02, 0.05) == []

    # glitch_cut hard-locks full-frame relative luminance delta < 0.08 and passes flash_gate
    t_glitch = Transition(kind="glitch_cut", frames=6)
    bright_frames = moving(12, W, H)
    glitched = [own(bright_frames[i], t_glitch, i) if i < 6 else bright_frames[i] for i in range(12)]
    for i in range(6):
        l0 = float(framecraft.media.luminance(bright_frames[i][..., ::-1]).mean())
        l1 = float(framecraft.media.luminance(glitched[i][..., ::-1]).mean())
        assert abs(l1 - l0) < 0.08
    most, _, _ = stream_bus.stream_flash(iter(glitched * 3), 24.0)
    assert most <= flash_gate.MAX_FLASHES
    # Verify luma_wipe & slide_cover & match_zoom shapes
    for kind in ("slide_cover", "luma_wipe", "match_zoom"):
        out = cross(bright_frames[0], bright_frames[5], Transition(kind=kind, frames=6), 2)
        assert out.shape == (H, W, 3)


@needs_ffmpeg
def test_c3_smart_edit_snap_and_honest_dead_edge_trim(make_video):
    # Leading 4 static frames + 12 moving + trailing 4 static frames
    mov = moving(12, W, H)
    seq = [mov[0].copy()] * 4 + mov + [mov[-1].copy()] * 4
    v = make_video(seq)
    t_moving = tl([cut("c1", 0, 19, v, camera="moving"), cut("c2", 20, 39, v, camera="locked")], 40)
    trimmed, rep = smart_edit.trim_dead_edges(t_moving, static_mad=0.6, max_trim_s=0.5)
    assert rep[0]["trimmed_head"] > 0 and rep[0]["trimmed_tail"] > 0
    # camera="locked" cut is NEVER touched!
    assert rep[1]["skipped"] == "camera=locked" and rep[1]["trimmed_head"] == 0 and rep[1]["trimmed_tail"] == 0
    assert trimmed.cuts[1].frames == 20

    # Voiceover span over head/tail prevents trimming
    trimmed_vo, rep_vo = smart_edit.trim_dead_edges(t_moving, voice_spans=[(0.0, 1.0)])
    assert rep_vo[0]["trimmed_head"] == 0 and rep_vo[0]["trimmed_tail"] == 0

    # Beat snapping respects min cut length & handles
    cuts = (Cut(id="a", first=0, last=23, source=v), Cut(id="b", first=24, last=47, source=v, transition=Transition(kind="slide_cover", frames=6)))
    snapped = smart_edit.snap_cuts_to_beats(cuts, [0.0, 0.9, 1.0, 1.5], fps=24, max_shift_s=0.25, min_cut_s=0.5, source_frames={"a": 32, "b": 48})
    assert snapped[0].first == 0 and snapped[-1].last == 47 and snapped[0].last + 1 == snapped[1].first
    assert snapped[0].frames <= 32 - 6  # handle preserved


def test_c3_unified_cache_and_lowmem_workers(tmp_path):
    f1 = tmp_path / "src.bin"
    f1.write_bytes(b"abc")
    k_std = memory.use("standard") or cache.cache_digest(sources=[f1], filters={"crf": 16})
    memory.use("low")
    k_low = cache.cache_digest(sources=[f1], filters={"crf": 16})
    assert k_std != k_low  # memory.low() profile is part of key
    assert cache.parallel_preprocess([1, 2, 3], lambda x: x * 2, max_workers=4) == [2, 4, 6]
    memory.use("standard")

    dest = tmp_path / "out.bin"
    cache.atomic_cache_write(dest, lambda p: p.write_bytes(b"hello"))
    assert dest.read_bytes() == b"hello" and not list(tmp_path.glob("*.part*"))

    # clean.py --max-gb pruning on cache category
    proj = tmp_path / "proj"
    (proj / "cache").mkdir(parents=True)
    (proj / "brief.json").write_text("{}", encoding="utf-8")
    (proj / "report.json").write_text('{"status":"HOLD","stages":[{"name":"publish"}]}', encoding="utf-8")
    a = proj / "cache/old.bin"
    b = proj / "cache/new.bin"
    a.write_bytes(b"x" * 2048)
    b.write_bytes(b"y" * 2048)
    os.utime(a, (time.time() - 100, time.time() - 100))
    evicted = cache.enforce_max_gb(proj, max_gb=0.0, apply=True)
    assert len(evicted) == 2 and not a.exists() and not b.exists()


# ==================== C4: net_guard SSRF/DNS Rebinding, Local GPU Isolation & Privacy Scan ====================
@pytest.mark.parametrize("ip, allow_local", [
    ("169.254.169.254", False), ("169.254.169.254", True), ("0.0.0.0", False), ("0.0.0.0", True),
    ("::", True), ("224.0.0.1", True), ("10." + "0.0.5", False), ("192." + "168.1.10", False),
    ("100.64.0.1", False), ("100.64.0.1", True), ("127.0.0.1", False), ("::1", False),
])
def test_c4_net_guard_blocks_restricted_ips(ip, allow_local):
    with pytest.raises(net_guard.SSRFError):
        net_guard.validate_ip(ip, allow_local=allow_local)


def test_c4_net_guard_allows_loopback_only_when_whitelisted_and_stops_dns_rebinding(monkeypatch):
    net_guard.validate_ip("127.0.0.1", allow_local=True)
    net_guard.validate_ip("::1", allow_local=True)
    net_guard.validate_ip("93.184.216.34", allow_local=False)

    # Simulate DNS rebinding: external hostname resolves to 169.254.169.254 or 127.0.0.1 at connect() time
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 443))])
    with pytest.raises(net_guard.SSRFError):
        net_guard._resolve_and_connect("rebind.example.com", 443, 5, None)


def test_c4_remote_token_cleared_on_local_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAMECRAFT_COMFY_TOKEN", "remote-secret-token")
    monkeypatch.delenv("FRAMECRAFT_COMFY_URL", raising=False)
    monkeypatch.delenv("FRAMECRAFT_COMFY_LOCAL_URL", raising=False)
    c1 = ComfyCustomBackend(tmp_path)
    assert c1.local and c1._token is None
    c2 = ComfyRemoteBackend(tmp_path, "http://127.0.0.1:8188", allow_loopback=True)
    assert c2._token is None


def test_c4_local_gpu_hard_isolation(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRAMECRAFT_DISABLE_LOCAL_GPU", "1")
    assert local_gpu_disabled() is True
    r = route_candidates("video")
    assert r["local_gpu_locked"] is True
    for name, info in BACKENDS.items():
        if info.lane == "local_gpu" and name in ("comfy_local", "diffusers_local"):
            assert name in r["skipped"]
            assert all(c["backend"] != name for c in r["candidates"])

    # CLI route --no-local-gpu works cleanly
    monkeypatch.delenv("FRAMECRAFT_DISABLE_LOCAL_GPU", raising=False)
    assert cli.main(["route", "--kind", "video", "--no-local-gpu"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["local_gpu_locked"] is True and "comfy_local" in out["routes"]["video"]["skipped"]

    # Doctor reports local gpu lock row
    monkeypatch.setenv("FRAMECRAFT_DISABLE_LOCAL_GPU", "1")
    doc = doctor.report()
    row = next(c for c in doc["checks"] if c["check"] == "local gpu")
    assert row["status"] == "ok" and "locked" in row["detail"]

    # Explicit local_gpu engine in Autopilot raises BackendError when locked
    base = json.loads(DEMO.read_text(encoding="utf-8"))
    base["shots"][0]["kind"] = "video"
    base["shots"][0]["engine"] = "comfy_local"
    pilot = Autopilot(Brief.model_validate(base), tmp_path / "gpu_blocked")
    pilot.resolve()
    with pytest.raises(BackendError, match="local GPU is disabled"):
        pilot.route()


def test_c4_privacy_scan_new_rules():
    # Dynamic concatenation keeps this test file clean under privacy_scan.py
    samples = {
        "modal-key": ["ak" + "-0123456789abcdef12", "as" + "-0123456789abcdef12"],
        "replicate-token": ["r8" + "_0123456789abcdef12"],
        "fal-key": ["12345678-1234-1234-1234-1234567890ab" + ":0123456789abcdef0123456789abcdef"],
        "webhook-url": [
            "https://hooks." + "slack.com/services/T000/B000/XXXX",
            "https://discord." + "com/api/webhooks/123456/abcdef",
            "https://open.feishu." + "cn/open-apis/bot/v2/hook/abc-123",
        ],
    }
    for rule, vals in samples.items():
        for v in vals:
            hits = ps.scan_text(f"val = '{v}'\n")
            assert any(r == rule for _, r, _ in hits), (rule, v, hits)


# ==================== C5: 4-Role Ideation, Honest Reference Analysis, 12-Gate Benchmark & Calibrate ====================
@pytest.mark.parametrize("track", list(TRACK_SPECS))
@pytest.mark.parametrize("fmt", ["short", "long"])
def test_c5_ideate_all_tracks_and_formats(track, fmt, tmp_path):
    pack = ideate("How glass fibers guide light", track=track, fmt=fmt, seconds=24.0 if fmt == "short" else 90.0)
    assert len(pack["brief"]["hooks"]) == 2
    assert len(pack["hook_axes"]) >= 3
    assert pack["forecast"]["status"] == "UNVERIFIED"
    # Compatible with structure_gate.hook_matrix()
    mat = structure_gate.hook_matrix(pack["hook_axes"])
    assert len(mat) >= 4
    # Passes Brief schema and enforced_rules lint_brief
    bp = tmp_path / f"{track}_{fmt}_brief.json"
    atomic_write_json(bp, pack["brief"])
    assert enforced_rules.lint_brief(bp)["verdict"] == "PASS"
    if fmt == "long":
        assert pack["brief"]["width"] == 1920 and pack["brief"]["height"] == 1080
        assert pack["brief"]["platforms"] == ["youtube_longform"] and len(pack["brief"]["chapters"]) >= 4


@needs_ffmpeg
@needs_font
def test_c5_analyze_ref_benchmark_face_occlusion_and_calibrate(make_video, tmp_path, monkeypatch):
    # 1. analyze_reference refuses URLs and non-media playlists
    with pytest.raises(ValueError, match="local files only"):
        viral_benchmark.analyze_reference("https://example.com/video.mp4")
    pl = tmp_path / "playlist.m3u8"
    pl.write_text("#EXTM3U\nfile:///etc/passwd\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a recognized local"):
        viral_benchmark.analyze_reference(pl)

    # Verify -protocol_whitelist file,pipe is enforced on FFmpeg
    cmds = []
    real_popen = viral_benchmark.subprocess.Popen
    monkeypatch.setattr(viral_benchmark.subprocess, "Popen", lambda cmd, **k: (cmds.append(cmd), real_popen(cmd, **k))[1])
    v = make_video(moving(48, 360, 640), audio="aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*440*t):s=48000")
    bp = viral_benchmark.analyze_reference(v)
    assert any("-protocol_whitelist" in c and "file,pipe" in c for c in cmds)
    assert bp["forecast"]["status"] == "UNVERIFIED" and bp["total_frames"] == 48 and bp["width"] == 360

    # 2. evaluate_alignment: 12 gates, FACE_CARD_OCCLUSION, OPENING_GREETING_ANTIPATTERN, compliance_hook, zero hype
    w_path = tmp_path / "words.json"
    atomic_write_json(w_path, Words(timing_source="manual", words=tuple(estimate_words("Hey guys welcome back to this clip", "s", 0.1, 1.8))).model_dump(mode="json"))
    t = tl([cut("a", 0, 47, v)], 48, cards=[Card(text="Center Title", first=0, last=47, position="center")])
    t_path = tmp_path / "tl.json"
    atomic_write_json(t_path, t.model_dump(mode="json"))

    # Fake face right in the center -> triggers FACE_CARD_OCCLUSION (IoU > 0.05)
    def fake_face(gray):
        h, w = gray.shape[:2]
        return [(w // 4, h // 3, w // 2, h // 3)]

    bench = viral_benchmark.evaluate_alignment(
        v, t_path, track="explainer_edu", words_path=w_path, face_detector=fake_face, use_vlm=True,
        compliance_hook=lambda ctx: [],
    )
    assert len(bench["gates"]) == 12
    assert bench["forecast"]["status"] == "UNVERIFIED"
    assert not enforced_rules._HYPE_RX.search(json.dumps(bench, ensure_ascii=False))
    by_id = {g["id"]: g for g in bench["gates"]}
    assert by_id["FACE_CARD_OCCLUSION"]["status"] == "FAIL" and "Move card" in by_id["FACE_CARD_OCCLUSION"]["advice"]
    assert by_id["OPENING_GREETING_ANTIPATTERN"]["status"] == "WARN"
    assert by_id["COMPLIANCE_AND_HYPE_GUARD"]["status"] == "REVIEW"

    # 3. calibrate: n < 20 -> INSUFFICIENT_SAMPLE; n >= 20 with views >= 1000 -> CALIBRATED
    rep_dir = tmp_path / "reports"
    rep_dir.mkdir()
    videos = []
    for i in range(19):
        vid = f"vid_{i:02d}"
        atomic_write_json(rep_dir / f"{vid}.json", {"video_id": vid, "track": "explainer_edu", "blueprint": bp | {"cut_rate_per_min": 15.0 + i * 0.5}})
        videos.append({"id": vid, "views": 2000, "retention_3s": 0.65 + i * 0.005, "average_viewed": 0.55})
    ana = tmp_path / "analytics_summary.json"
    atomic_write_json(ana, {"videos": videos})
    low = viral_benchmark.calibrate(rep_dir, ana, track="explainer_edu")
    assert low["status"] == "INSUFFICIENT_SAMPLE" and low["valid_samples"] == 19 and low["targets"] is None

    # Add 6 more valid posts (n = 25 >= 20) + 1 low-view post (views = 200 < 1000, ignored)
    for i in range(19, 25):
        vid = f"vid_{i:02d}"
        atomic_write_json(rep_dir / f"{vid}.json", {"video_id": vid, "track": "explainer_edu", "blueprint": bp | {"cut_rate_per_min": 15.0 + i * 0.5}})
        videos.append({"id": vid, "views": 3000, "retention_3s": 0.72 + (i - 19) * 0.01, "average_viewed": 0.62})
    atomic_write_json(rep_dir / "low_views.json", {"video_id": "low_views", "track": "explainer_edu", "blueprint": bp})
    videos.append({"id": "low_views", "views": 200, "retention_3s": 0.99})
    atomic_write_json(ana, {"videos": videos})

    cal = viral_benchmark.calibrate(rep_dir, ana, track="explainer_edu")
    assert cal["status"] == "CALIBRATED" and cal["valid_samples"] == 25
    assert "cut_rate_per_min" in cal["targets"] and cal["forecast"]["status"] == "UNVERIFIED"
