"""Comprehensive unit tests for v3.0 auto-editing, YuNet face detection, B-Roll, profile, harness, SDK, and Studio UI."""
from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

import reelforge
from reelforge import harness, profile
from reelforge.audio.words import Word
from reelforge.clip import clipper, faces, reframe, scenes, silence
from reelforge.media import Encoder, probe
from reelforge.post import broll, smart_edit
from reelforge.post.master_assembler import Cut, Timeline
from reelforge.studio.server import AutocutArgs
from reelforge.studio.server import Studio as WebStudio


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    pcm = np.clip(samples * 32767.0, -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, sr, 0, "NONE", ""))
        f.writeframes(pcm.tobytes())
    return path


def _make_clip(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    h, w = frames[0].shape[:2]
    with Encoder(path, w, h, fps) as enc:
        for fr in frames:
            enc.write(fr.tobytes())
    return path


# ---- 1. YuNet ONNX face detector (OpenCV 4 & 5, buffer load, gray/BGR) ----
def test_yunet_loads_from_memory_and_accepts_gray_and_bgr():
    det = faces.yunet()
    assert det is not None, "bundled YuNet ONNX should load on OpenCV 4 & 5"
    assert faces.detector_name() == "YuNet ONNX (bundled)"
    # Dynamic size changes & both 2D gray and 3ch BGR must never raise cv2.error
    assert det(np.zeros((120, 160), dtype=np.uint8)) == []
    assert det(np.zeros((240, 320, 3), dtype=np.uint8)) == []


# ---- 2. Critically-damped spring smooth: zero overshoot & velocity reset on cut ----
def test_smooth_critically_damped_zero_overshoot_and_cut_reset():
    # Step response from 100 -> 300 at frame 10 (no cut): must never overshoot 300
    targets = np.array([100.0] * 10 + [300.0] * 60)
    out = reframe.smooth(targets, fps=24.0, dead=0.0, cuts=(), tau_s=0.3)
    assert out.max() <= 300.0 + 1e-6
    assert out[-1] > 295.0
    # With a hard cut at frame 30 jumping to 50: must jump immediately with zero ghost drift
    targets2 = np.array([100.0] * 10 + [300.0] * 20 + [50.0] * 30)
    out2 = reframe.smooth(targets2, fps=24.0, dead=0.0, cuts=(30,), tau_s=0.3)
    assert math.isclose(out2[30], 50.0, abs_tol=1e-6)
    assert math.isclose(out2[31], 50.0, abs_tol=1e-6)


# ---- 3. Adaptive speech-band silence threshold & asymmetric padding ----
def test_adaptive_silence_floor_ignores_60hz_hum_and_clamps_fast_speech(tmp_path: Path):
    sr = 48000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    # 1s quiet with 60Hz HVAC hum + 1s 1000Hz speech + 1s quiet with 60Hz hum
    hum = 0.08 * np.sin(2 * np.pi * 60.0 * t)
    sig = hum.copy()
    sig[sr:2 * sr] += 0.35 * np.sin(2 * np.pi * 1000.0 * t[sr:2 * sr])
    w_hum = _write_wav(tmp_path / "hum.wav", sig, sr)
    th = silence.adaptive_threshold_db(w_hum)
    assert -50.0 <= th <= -28.0
    q = silence.silences(w_hum, "auto", 0.4)
    assert len(q) >= 2  # both quiet ends detected despite 60Hz hum

    # Continuous speech with narrow dynamic range must fall back to -40.0 (never chop speech)
    cont = 0.25 * np.sin(2 * np.pi * 1000.0 * t)
    w_cont = _write_wav(tmp_path / "cont.wav", cont, sr)
    assert silence.adaptive_threshold_db(w_cont) == -40.0

    # Asymmetric padding keeps 120ms after speech (start of silence) and 80ms before speech (end of silence)
    runs, _ = silence.keep([(1.0, 2.0)], frames=72, fps=reframe.Fraction(24, 1), pad_s=0.1, pad_start_s=0.08, pad_end_s=0.12)
    assert len(runs) == 2
    assert runs[0].count >= 27  # 1.12s * 24 = 26.88 -> 27 frames


# ---- 4. Clipper word-never-split invariant & LLM offline fallback ----
def test_clipper_never_splits_inside_word_even_on_continuous_speech():
    # 20s of unbroken speech: one word every 0.45s, gap only 0.02s (< PAUSE_S=0.3)
    words = tuple(Word(word=f"w{i}", start_s=round(i * 0.45, 3), end_s=round(i * 0.45 + 0.43, 3), segment_id="s1", line_idx=0) for i in range(44))
    marks = clipper.edges([], None, words, 20.0)
    cands = list(clipper.candidates(20.0, 6.0, marks, words=words))
    assert cands, "should still produce valid candidates"
    for a, b in cands:
        for w in words:
            assert not (w.start_s + 1e-6 < a < w.end_s - 1e-6), f"start {a} split word {w}"
            assert not (w.start_s + 1e-6 < b < w.end_s - 1e-6), f"end {b} split word {w}"


# ---- 5. Adaptive scene detection rejects single-frame camera flash ----
def test_adaptive_scene_detector_rejects_single_frame_flash(tmp_path: Path):
    base = np.full((96, 160, 3), (30, 60, 120), dtype=np.uint8)
    base[20:60, 40:100] = (40, 180, 210)
    flash = np.full((96, 160, 3), 255, dtype=np.uint8)
    scene2 = np.full((96, 160, 3), (200, 50, 40), dtype=np.uint8)
    scene2[10:80, 10:70] = (20, 220, 40)
    # Frames 0..19 base, frame 20 single-frame flash, 21..39 base, 40..59 scene2 (real cut at 40)
    seq = [base] * 20 + [flash] + [base] * 19 + [scene2] * 20
    vid = _make_clip(tmp_path / "flash.mp4", seq)
    cuts = scenes.detect_adaptive_cuts(vid, probe(vid), min_scene_frames=8)
    assert 40 in cuts
    assert 20 not in cuts and 21 not in cuts


# ---- 6. In-cut peak-to-beat trim alignment preserves frame/handle/same-source invariants ----
def test_align_peaks_to_beats_preserves_invariants_and_same_source(tmp_path: Path):
    # 60-frame source with bright motion spike at frame 30
    frames = [np.full((64, 64, 3), 20, dtype=np.uint8) for _ in range(60)]
    frames[30] = np.full((64, 64, 3), 240, dtype=np.uint8)
    src = _make_clip(tmp_path / "src.mp4", frames)
    # Two cuts sharing the same source: cut1 [0..23] trim=0, cut2 [24..47] trim=24
    tl = Timeline(
        width=64, height=64, fps=24, total_frames=48,
        cuts=(
            Cut(id="c1", first=0, last=23, source=src, trim=0),
            Cut(id="c2", first=24, last=47, source=src, trim=24),
        ),
    )
    out_tl, rep = smart_edit.align_peaks_to_beats(tl, [0.5, 1.25], max_shift_s=0.4)
    assert out_tl.total_frames == 48
    assert [(c.first, c.last) for c in out_tl.cuts] == [(0, 23), (24, 47)]
    # Same-source spans must remain strictly disjoint
    c1, c2 = out_tl.cuts
    assert c1.trim + c1.frames <= c2.trim or c2.trim + c2.frames <= c1.trim


# ---- 7. Auto B-Roll preserves exact resumed_trim for 0-frame lip-sync ----
def test_broll_inserter_offsets_resumed_trim_for_zero_lipsync_lag(tmp_path: Path):
    talk = _make_clip(tmp_path / "talk.mp4", [np.full((64, 64, 3), 80, dtype=np.uint8)] * 192)  # 8s @ 24fps
    br = _make_clip(tmp_path / "br.mp4", [np.full((64, 64, 3), 180, dtype=np.uint8)] * 72)       # 3s @ 24fps
    tl = Timeline(width=64, height=64, fps=24, total_frames=192, cuts=(Cut(id="t1", first=0, last=191, source=talk, trim=0),))
    out_tl, rep = broll.insert_broll(tl, [br], min_talk_s=5.0, protect_head_s=1.5, insert_s=2.0)
    assert len(rep) == 1 and len(out_tl.cuts) == 3
    ca, cb, cc = out_tl.cuts
    assert ca.frames + cb.frames + cc.frames == 192
    assert ca.first == 0 and cc.last == 191
    assert cb.source == br and cb.frames == 48
    assert cc.trim == ca.trim + ca.frames + cb.frames  # 0-frame lip-sync invariant!


# ---- 8. Orthogonal hardware profile & --no-local-gpu isolation ----
def test_profile_detect_respects_local_gpu_lock_and_threshold(monkeypatch):
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    with patch.object(profile, "_probe_nvidia") as nv:
        p = profile.detect(probe_services=True)
    nv.assert_not_called()
    assert p["local_gpu_locked"] is True and p["effective_local_tier"] == "cpu" and p["dynamic_vram_handoff"] is False

    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    # 24GB GPU after display overhead (~23500 MiB) must classify as high_vram_gpu (>= 22000 MiB)
    with patch.object(profile, "_probe_nvidia", return_value=("RTX-Test", 23500, 22000)):
        p2 = profile.detect(probe_services=False)
    assert p2["local_tier"] == "high_vram_gpu" and p2["effective_local_tier"] == "high_vram_gpu"


# ---- 9. Harness setup: dry-run default, sandbox root rejection, JSONC safety, TOML marker block ----
def test_harness_setup_security_and_idempotency(tmp_path: Path):
    with pytest.raises(ValueError, match="home directory"):
        harness.validate_sandbox_root(Path.home())
    with pytest.raises(ValueError, match="filesystem root"):
        harness.validate_sandbox_root(Path(tmp_path.anchor))

    fake_home = tmp_path / "h"
    fake_proj = tmp_path / "p"
    sandbox = tmp_path / "sandbox_out"
    fake_home.mkdir()
    fake_proj.mkdir()

    # JSONC file with comment must NOT be overwritten
    cursor_cfg = fake_home / ".cursor" / "mcp.json"
    cursor_cfg.parent.mkdir(parents=True)
    cursor_cfg.write_text('{\n  // user comment\n  "mcpServers": {}\n}\n', encoding="utf-8")

    # Dry-run writes nothing
    r_dry = harness.setup_harnesses(sandbox, targets=("claude", "codex", "cursor"), apply=False, home_dir=fake_home, project_dir=fake_proj)
    assert r_dry["mode"] == "dry_run"
    assert not (fake_proj / ".mcp.json").exists()
    assert r_dry["targets"]["cursor"]["mcp"]["status"] == "skipped_jsonc"

    # Apply writes claude .mcp.json + codex config.toml with -P, skips JSONC cursor
    r_app = harness.setup_harnesses(sandbox, targets=("claude", "codex", "cursor"), apply=True, home_dir=fake_home, project_dir=fake_proj)
    assert r_app["targets"]["claude"]["mcp"]["status"] == "updated"
    assert r_app["targets"]["codex"]["mcp"]["status"] == "updated"
    assert r_app["targets"]["cursor"]["mcp"]["status"] == "skipped_jsonc"
    mcp_data = json.loads((fake_proj / ".mcp.json").read_text(encoding="utf-8"))
    assert mcp_data["mcpServers"]["reelforge"]["args"][:3] == ["-P", "-m", "reelforge"]

    # Second apply is idempotent (unchanged)
    r_again = harness.setup_harnesses(sandbox, targets=("claude", "codex"), apply=True, home_dir=fake_home, project_dir=fake_proj)
    assert r_again["targets"]["claude"]["mcp"]["status"] == "unchanged"
    assert r_again["targets"]["codex"]["mcp"]["status"] == "unchanged"


# ---- 10. Top-level PEP 562 lazy Studio SDK & Studio Web UI security ----
def test_lazy_studio_import_and_safety_invariants(tmp_path: Path, monkeypatch):
    # Importing reelforge top-level must not eagerly load reelforge.api
    r = subprocess.run([sys.executable, "-c", "import sys, reelforge; print('reelforge.api' in sys.modules)"],
                       capture_output=True, text=True, check=True)
    assert r.stdout.strip() == "False"

    Studio = reelforge.Studio
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    s = Studio.auto(root=tmp_path, probe_services=False)
    assert s.profile["effective_local_tier"] == "cpu"
    with pytest.raises(Exception, match="local GPU is disabled"):
        s.comfy()

    # Studio Web UI: /api/vram respects lock and caches; /api/autocut refuses path traversal
    proj = tmp_path / "demo"
    proj.mkdir()
    (proj / "brief.json").write_text("{}", encoding="utf-8")
    ws = WebStudio(tmp_path)
    snap = ws.vram_status()
    assert snap["local_gpu_locked"] is True and snap["free_mib"] is None and snap["allow_local_gpu_submit"] is False
    assert ws.workflows("demo") == []
    with pytest.raises(Exception, match="filename inside the project"):
        ws.autocut(AutocutArgs(project="demo", source="../outside.mp4"))


# ---------- Carbon Round 2 regression tests ----------
def test_studio_make_from_demo_brief_returns_hold(tmp_path):
    """Studio.make() must invoke Autopilot(...).run() cleanly and return a HOLD dict."""
    from reelforge import Studio
    from reelforge.pipeline.autopilot import DEMO

    s = Studio(tmp_path, hw={"effective_local_tier": "cpu_only"})
    rep = s.make(DEMO, out=tmp_path / "demo_run", draft=True)
    assert isinstance(rep, dict)
    assert rep["status"] == "HOLD"


def test_local_gpu_lock_blocks_llm_and_local_backends(tmp_path, monkeypatch):
    """Empty routes stay empty, LocalLLMRouter.ask skips local GPU routes, and submit() respects local_gpu_disabled."""
    from reelforge.backends.base import BackendError, JobSpec
    from reelforge.backends.comfy_local import ComfyLocalBackend
    from reelforge.backends.diffusers_local import DiffusersLocalBackend
    from reelforge.backends.local_llm_router import LocalLLMRouter, Route

    r_empty = LocalLLMRouter([])
    assert r_empty.routes == ()
    with pytest.raises(BackendError, match="no LLM routes configured"):
        r_empty.ask("hi", {"type": "object"}, lambda d: d)

    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    r_gpu = LocalLLMRouter([Route(name="local-gpu", url="http://127.0.0.1:8080/v1", uses_gpu=True)])
    with pytest.raises(BackendError, match="local GPU disabled"):
        r_gpu.ask("hi", {"type": "object"}, lambda d: d)

    job = JobSpec(id="j1", project="p", kind="video", prompt="waves", width=512, height=512, fps=24, num_frames=17)
    with pytest.raises(BackendError, match="local GPU is disabled"):
        ComfyLocalBackend(tmp_path).submit(job)
    with pytest.raises(BackendError, match="local GPU is disabled"):
        DiffusersLocalBackend(tmp_path).submit(job)


def test_harness_toml_non_bmp_unicode_and_bad_mcp_servers(tmp_path):
    """Non-BMP Unicode paths must produce valid TOML 1.0, and non-dict mcpServers must be skipped safely."""
    from reelforge import harness

    home = tmp_path / "home"
    proj = tmp_path / "proj"
    sandbox = tmp_path / "out_\U00020000"
    home.mkdir()
    proj.mkdir()
    (proj / ".mcp.json").write_text('{"mcpServers": ["not-a-dict"]}\n', encoding="utf-8")

    res = harness.setup_harnesses(sandbox, targets=("claude", "codex"), apply=True, home_dir=home, project_dir=proj)
    assert res["targets"]["claude"]["mcp"]["status"] == "skipped_invalid"
    assert res["targets"]["codex"]["mcp"]["status"] == "updated"

    with pytest.raises(ValueError, match="home directory"):
        harness.setup_harnesses(home, targets=("codex",), apply=False, home_dir=home, project_dir=proj)


def test_silence_stereo_out_of_phase_hum_no_rectification_artifact(tmp_path):
    """Stereo out-of-phase 60 Hz hum must not gain +10 dB harmonics in 300-3400 Hz band."""
    from reelforge.clip import silence

    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2 * np.pi * 60.0 * t)
    stereo = np.stack([tone, -tone], axis=1)
    mono_p, stereo_p = tmp_path / "m.wav", tmp_path / "s.wav"
    for p, ch, arr in ((mono_p, 1, tone), (stereo_p, 2, stereo)):
        with wave.open(str(p), "wb") as f:
            f.setnchannels(ch)
            f.setsampwidth(2)
            f.setframerate(sr)
            f.writeframes((arr * 32767).astype("<i2").tobytes())
    lm, step_m = silence._speech_band_db(mono_p)
    ls, step_s = silence._speech_band_db(stereo_p)
    assert abs(step_m - 0.01) < 1e-4 and abs(step_s - 0.01) < 1e-4
    assert abs(float(np.median(ls)) - float(np.median(lm))) < 1.0


def test_broll_dedups_and_filters_fps_and_protects_global_head(tmp_path):
    """insert_broll skips mismatched FPS, deduplicates paths, and enforces global protect_head_s across cuts."""
    from reelforge.post import broll
    from reelforge.post.master_assembler import Cut, Timeline

    talk = tmp_path / "talk.mp4"
    br24 = tmp_path / "br24.mp4"
    br30 = tmp_path / "br30.mp4"
    _make_clip(talk, [np.full((180, 320, 3), (i * 3) % 255, dtype=np.uint8) for i in range(200)], fps=24)
    _make_clip(br24, [np.full((180, 320, 3), (i * 5) % 255, dtype=np.uint8) for i in range(72)], fps=24)
    _make_clip(br30, [np.full((180, 320, 3), (i * 7) % 255, dtype=np.uint8) for i in range(72)], fps=30)

    tl = Timeline(
        width=320, height=180, fps=24, total_frames=200,
        cuts=(
            Cut(id="c0", first=0, last=23, source=talk, trim=0),
            Cut(id="c1", first=24, last=199, source=talk, trim=24),
        ),
    )
    out_tl, rep = broll.insert_broll(tl, [br30, br24, br24], min_talk_s=5.0, protect_head_s=4.0, insert_s=2.0)
    assert len(rep) == 1
    assert rep[0]["broll"] == "br24.mp4"
    assert rep[0]["first"] >= round(4.0 * 24)  # global head protected across c0 + c1
    assert out_tl.source_errors() == []


def test_legacy_framecraft_ledger_migration_and_env_fallback(tmp_path, monkeypatch):
    """state_dir() migrates ~/.framecraft/{receipts.json,fal_ledger.json} once and env_get falls back to FRAMECRAFT_*."""
    from reelforge.env import env_get
    from reelforge.publish import receipts

    monkeypatch.delenv("REELFORGE_STATE_DIR", raising=False)
    monkeypatch.delenv("FRAMECRAFT_STATE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    legacy = tmp_path / ".framecraft"
    legacy.mkdir()
    (legacy / "receipts.json").write_text('{"version": 1, "receipts": {}}', encoding="utf-8")
    (legacy / "fal_ledger.json").write_text('{"entries": []}', encoding="utf-8")

    sd = receipts.state_dir()
    assert sd == tmp_path / ".reelforge"
    assert (sd / "receipts.json").is_file()
    assert (sd / "fal_ledger.json").is_file()
    assert (legacy / "receipts.json").is_file()  # never deletes legacy copy

    monkeypatch.delenv("REELFORGE_COMFY_LOCAL_URL", raising=False)
    monkeypatch.setenv("FRAMECRAFT_COMFY_LOCAL_URL", "http://127.0.0.1:8188")
    assert env_get("COMFY_LOCAL_URL") == "http://127.0.0.1:8188"
    monkeypatch.setenv("REELFORGE_COMFY_LOCAL_URL", "http://127.0.0.1:9188")
    assert env_get("COMFY_LOCAL_URL") == "http://127.0.0.1:9188"
