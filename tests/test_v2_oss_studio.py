"""Tests for FrameCraft v2.0.0 upgrades: enforced rules, JSON Schema CLI, audio realism gate, visual rhythm gate,
pluggable OSS TTS/MMAudio adapters, OpenCut/Remotion export, and ComfyUI workflow recipes."""
from __future__ import annotations

import http.server
import io
import json
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from framecraft import cli
from framecraft.audio.tts_adapters import ChatterboxTTSProvider, F5TTSProvider, KokoroFastAPIProvider, MMAudioFoleyAdapter
from framecraft.backends.base import BackendError
from framecraft.export.bundle import EXPORTERS
from framecraft.export.opencut_remotion import to_opencut, to_remotion_props, write_web_exports
from framecraft.post.master_assembler import Card, Cut, Look, Timeline
from framecraft.qa.audio_realism_gate import analyze_waveform, check_foley
from framecraft.qa.enforced_rules import export_schema, lint_brief, lint_prompt, lint_web_renderer
from framecraft.qa.visual_rhythm_gate import PRESETS, analyze_sequence, check_brief

ROOT = Path(__file__).resolve().parents[1]


def _make_wav_bytes(freq: float, amp: float, duration_s: float = 0.5, sr: int = 48000) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    samples = np.clip(amp * np.sin(2.0 * np.pi * freq * t), -1.0, 1.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((samples * 32767).astype("<i2").tobytes())
    return buf.getvalue()


# 1. Enforced prose rules + authoritative schema CLI
def test_enforced_rules_prompt_and_web_renderer_and_schema(capsys):
    bad = lint_prompt("8K masterpiece ultra detailed corn field, guaranteed viral 100m views", cause="")
    assert bad["verdict"] == "FAIL"
    assert any("PROMPT_FILLER_WORDS" in f for f in bad["fails"])
    assert any("UNVERIFIED_VIEW_CLAIM" in f for f in bad["fails"])

    good = lint_prompt("Sunlit ocean wave crest approaching shallow sandbar", cause="Seabed friction slows the inner wave front")
    assert good["verdict"] == "PASS" and good["fails"] == []

    # Real built-in web_renderer must pass determinism lint
    wr = lint_web_renderer()
    assert wr["verdict"] == "PASS", wr

    # Schema CLI exports exact Pydantic schemas
    assert cli.main(["schema", "brief"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert "properties" in schema and "hooks" in schema["properties"] and "shots" in schema["properties"]
    assert "properties" in export_schema("timeline")
    assert "properties" in export_schema("job")
    assert "properties" in export_schema("words")

    # Example brief passes lint_brief
    assert lint_brief(ROOT / "examples/brief.json")["verdict"] == "PASS"


# 2. Physical Foley audio realism gate (solves real-world husk/wrapper loudness defect)
def test_audio_realism_gate_blocks_plastic_wrapper_and_loud_husk():
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float32) / sr
    # Loud 7.5 kHz crinkle at -12 dBFS simulating Food_wrapper_crumpling on a corn husk!
    loud_plastic = 0.25 * np.sin(2 * np.pi * 7500 * t)
    bad = check_foley("corn_husk", samples=loud_plastic, sr=sr, source_name="Food_wrapper_crumpling.ogg", bgm_rms_dbfs=-22.0)
    assert bad["verdict"] == "FAIL"
    codes = " ".join(bad["fails"])
    assert "WRONG_MATERIAL_PROXY" in codes
    assert "FOLEY_TOO_LOUD" in codes
    assert "FOLEY_OVERPOWERS_BGM" in codes
    assert "PLASTIC_HF_HARSHNESS" in codes

    # Gentle organic 800 Hz rustle at -32 dBFS passes cleanly
    soft_leaf = 0.025 * np.sin(2 * np.pi * 800 * t)
    ok = check_foley("husk", samples=soft_leaf, sr=sr, source_name="dry_husk_soft_rustle.wav", bgm_rms_dbfs=-22.0)
    assert ok["verdict"] == "PASS", ok

    # Sub-80 Hz rumble warns to apply 80 Hz HPF
    rumble = 0.02 * np.sin(2 * np.pi * 40 * t)
    r = check_foley("leaf", samples=rumble, sr=sr, source_name="leaf_wind.wav")
    assert any("LOW_END_RUMBLE" in w for w in r["warnings"])
    assert analyze_waveform(np.array([], dtype=np.float32))["rms_dbfs"] == -120.0


# 3. Anti-repetition visual rhythm gate (solves 72% corn monotony defect)
def test_visual_rhythm_gate_catches_monotony_and_passes_varied_brief():
    # Simulate 11 corn shots out of 15 (73% share, 6 consecutive corn cuts!)
    corn_labels = ["corn", "corn", "corn", "corn", "corn", "corn", "lab", "corn", "corn", "packet", "corn"]
    corn_durs = [2.5] * len(corn_labels)
    bad = analyze_sequence(corn_labels, corn_durs, PRESETS["viral_short"])
    assert bad["verdict"] == "FAIL"
    assert any("CONSECUTIVE_SUBJECT_REPEAT" in f for f in bad["fails"])
    assert any("SUBJECT_DOMINANCE_MONOTONY" in f for f in bad["fails"])
    assert bad["forecast"]["status"] == "UNVERIFIED"

    # Varied 4-shot brief passes cleanly
    ok = check_brief(ROOT / "examples/brief.json", preset="viral_short")
    assert ok["verdict"] == "PASS", ok
    assert ok["forecast"]["status"] == "UNVERIFIED"


# 4. Pluggable OSS TTS + MMAudio adapters with fake local HTTP server + security & consent gates
def test_oss_tts_and_mmaudio_adapters_fake_server(tmp_path):
    wav_bytes = _make_wav_bytes(600.0, 0.02, 0.4)  # gentle -37 dBFS organic wave

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Kokoro-FastAPI
        k = KokoroFastAPIProvider(base).speak("Ocean waves bend.", tmp_path / "kokoro.wav")
        assert Path(k["path"]).is_file() and k["rights"]["commercial_use"] == "unknown"

        # Chatterbox (no clone)
        cb = ChatterboxTTSProvider(base).speak("Hello.", tmp_path / "cb.wav")
        assert Path(cb["path"]).is_file()

        # Voice cloning without consent MUST fail
        ref = tmp_path / "ref.wav"
        ref.write_bytes(wav_bytes)
        with pytest.raises(BackendError, match="consent_recorded"):
            ChatterboxTTSProvider(base).speak("Hi", tmp_path / "cb2.wav", ref_audio=ref, consent_recorded=False)
        with pytest.raises(BackendError, match="consent_recorded"):
            F5TTSProvider(base).speak("Hi", tmp_path / "f5.wav", ref_audio=ref, ref_text="hello", consent_recorded=False)

        # F5-TTS with explicit consent succeeds
        f5 = F5TTSProvider(base).speak("Hi", tmp_path / "f5.wav", ref_audio=ref, ref_text="hello", consent_recorded=True)
        assert Path(f5["path"]).is_file()

        # MMAudio video-to-Foley runs audio_realism_gate automatically
        vid = tmp_path / "clip.mp4"
        vid.write_bytes(b"fake_mp4_bytes")
        mm = MMAudioFoleyAdapter(base).synthesize_foley(vid, "gentle leaves rustle", "leaf", tmp_path / "foley.wav", bgm_rms_dbfs=-22.0)
        assert mm["realism_gate"]["verdict"] == "PASS"

        # Non-local plain HTTP MUST be refused
        with pytest.raises(BackendError, match="insecure non-local"):
            KokoroFastAPIProvider("http://evil.example.com").speak("Hi", tmp_path / "bad.wav")
    finally:
        srv.shutdown()
        srv.server_close()


# 5. OpenCut + Remotion exporters & new ComfyUI recipes
def test_opencut_and_remotion_export_and_comfy_recipes(tmp_path):
    assert "opencut" in EXPORTERS and "remotion" in EXPORTERS
    clip = tmp_path / "shot.mp4"
    clip.write_bytes(b"placeholder")
    tl = Timeline(
        width=720, height=1280, fps=24, total_frames=48,
        cuts=(Cut(id="s1", first=0, last=23, source=clip), Cut(id="s2", first=24, last=47, source=clip)),
        cards=(Card(text="Bend the wave", first=0, last=23, position="center"),),
        look=Look(lut="cool_tech", grain=1.0),
    )
    oc, oc_lost = to_opencut(tl, voice=tmp_path / "v.wav", bed=tmp_path / "b.wav")
    rm, rm_lost = to_remotion_props(tl, voice=tmp_path / "v.wav", bed=tmp_path / "b.wav")
    assert oc["schema"] == "opencut.project.v1" and len(oc["tracks"]) == 4 and oc_lost
    assert rm["schema"] == "framecraft.remotion.props.v1" and sum(s["durationInFrames"] for s in rm["sequences"]) == 48 and rm_lost
    res = write_web_exports(tl, tmp_path / "web")
    assert (tmp_path / "web/opencut_project.json").is_file() and (tmp_path / "web/remotion_props.json").is_file() and len(res["files"]) == 2

    # ComfyUI recipes are valid API workflow JSON
    for name in ("ltx_video_api.json", "mmaudio_foley_api.json"):
        wf = json.loads((ROOT / "examples/comfy_workflows" / name).read_text(encoding="utf-8"))
        assert isinstance(wf, dict) and all("class_type" in v and "inputs" in v for v in wf.values())


# 6. Zero-to-viral blueprint, procedural micro-SFX, 5-platform safezone, and unified Flow/Colab production audit
def test_viral_blueprint_sfx_safezone_and_production_audit(tmp_path, capsys):
    from framecraft.audio.sfx_synth import write_sfx_wav
    from framecraft.planner.viral_blueprint import ARCHETYPES, build_viral_blueprint
    from framecraft.qa.production_audit import audit_production_plan
    from framecraft.qa.safezone_gate import check_box

    # Every viral archetype generates a valid Brief passing rhythm & Foley caps
    for arch in ARCHETYPES:
        bp = build_viral_blueprint("How Botanical Extracts Work", archetype=arch, seconds=24.0)
        assert bp["rhythm_audit"]["verdict"] == "PASS", (arch, bp["rhythm_audit"])
        assert bp["forecast"]["status"] == "UNVERIFIED"
        assert all(c["recommended_gain_dbfs"] < c["max_rms_dbfs"] for c in bp["foley_cues"])

    assert cli.main(["viral-plan", "--topic", "Ocean Optics", "--out", str(tmp_path / "vp")]) == 0
    capsys.readouterr()
    assert (tmp_path / "vp/brief.json").is_file() and (tmp_path / "vp/foley_cues.json").is_file()

    # Procedural micro-SFX passes audio_realism_gate out of the box
    for kind in ("organic_rustle", "soft_whoosh", "air_swell", "warm_sub_pulse"):
        res = write_sfx_wav(kind, tmp_path / f"{kind}.wav", seconds=0.4, bgm_rms_dbfs=-22.0)
        assert res["realism_gate"]["verdict"] == "PASS", (kind, res)

    # 5-platform UI safe-zone catches bottom/right collisions and passes centered safe box
    assert check_box((0.08, 0.15, 0.78, 0.72))["verdict"] == "PASS"
    bad_box = check_box((0.02, 0.05, 0.96, 0.95))
    assert bad_box["verdict"] == "FAIL" and len(bad_box["fails"]) == 5

    # Unified production audit catches repetition + wrong Foley proxy AND schedules Flow + Colab tasks
    plan = {
        "name": "test_campaign_film",
        "bgm_rms_dbfs": -22.0,
        "cuts": [
            {"id": "c1", "subject": "hook_macro", "seconds": 2.0},
            {"id": "c2", "subject": "raw_plant", "seconds": 3.0},
            {"id": "c3", "subject": "mechanism_3d", "seconds": 4.0},
            {"id": "c4", "subject": "daily_ritual", "seconds": 2.5},
            {"id": "c5", "subject": "packshot", "seconds": 3.5},
        ],
        "foley_cues": [
            {"id": "f1", "material": "husk", "source_name": "gentle_leaf_rustle.wav", "gain_dbfs": -30.0},
            {"id": "f2", "material": "pour", "source_name": "water_pour.wav", "gain_dbfs": -22.0},
        ],
        "prompts": [
            {"id": "p1", "prompt": "Morning sunlight sweeps across glass vessel", "cause": "Pouring cold tea creates ripples"},
        ],
        "tasks": [
            {"id": "kf1", "lane": "flow", "project": "pA", "duration_s": 60.0, "credits": 0},
            {"id": "vid1", "lane": "flow", "project": "pA", "duration_s": 120.0, "credits": 24, "deps": ["kf1"]},
            {"id": "3d1", "lane": "colab", "project": "pA", "duration_s": 180.0, "credits": 0},
            {"id": "asm", "lane": "local", "project": "pA", "duration_s": 30.0, "deps": ["vid1", "3d1"]},
        ],
        "credit_budget": 48,
    }
    ok_audit = audit_production_plan(plan)
    assert ok_audit["verdict"] == "PASS", ok_audit
    assert ok_audit["schedule"]["verified"] is True and ok_audit["schedule"]["total_credits"] == 24

    # Inject bad plastic wrapper Foley -> audit MUST fail
    plan["foley_cues"].append({"id": "bad", "material": "husk", "source_name": "Food_wrapper_crumpling.ogg", "gain_dbfs": -18.0})
    bad_audit = audit_production_plan(plan)
    assert bad_audit["verdict"] == "FAIL" and any("WRONG_MATERIAL_PROXY" in f for f in bad_audit["fails"])

