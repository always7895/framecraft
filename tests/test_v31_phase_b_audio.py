"""Phase B (Audio & Multi-Speaker Pipeline) tests for ReelForge v3.1.0."""
from __future__ import annotations

import http.server
import io
import json
import threading
import wave
from pathlib import Path

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from pydantic import ValidationError
from test_autopilot import brief

from reelforge import cli
from reelforge.audio import sfx_synth, tts
from reelforge.audio.sfx_synth import KIND_MATERIAL, synthesize_sfx, write_sfx_wav
from reelforge.audio.tts import PROVIDERS, TTSProvider
from reelforge.audio.tts_adapters import (
    ChatterboxTTSAdapter,
    ChatterboxTTSProvider,
    F5TTSAdapter,
    F5TTSProvider,
    KokoroFastAPIProvider,
    KokoroFastAPITTSAdapter,
    MMAudioFoleyAdapter,
)
from reelforge.audio.voiceover import Segment, pack_shot_segments, provider, resolve_segment_voice
from reelforge.audio.words import Words, estimate_words, speech_seconds
from reelforge.backends.base import BackendError, Quiet
from reelforge.export.bundle import found
from reelforge.media import AudioDurationMismatchError, audio_seconds, run, sha256_file, tool
from reelforge.pipeline.autopilot import Autopilot, Brief
from reelforge.pipeline.timing import resolve_timing
from reelforge.post import audio_master
from reelforge.post.audio_master import SCORE_MOODS, ShotFoley, duck, master, mix_foley, prepare_bed, score
from reelforge.qa.audio_realism_gate import CEILINGS, analyze_waveform, check_foley
from reelforge.schema.drama_bible import Character


def _make_mono_wav_bytes(freq: float = 440.0, amp: float = 0.15, seconds: float = 0.4, sr: int = 48000) -> bytes:
    t = np.arange(round(sr * seconds), dtype=np.float32) / sr
    samples = np.clip(amp * np.sin(2.0 * np.pi * freq * t), -1.0, 1.0)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((samples * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _write_stereo_tone(path: Path, freq: float, seconds: float, amp: float = 0.25, sr: int = 48000) -> Path:
    t = np.arange(round(sr * seconds), dtype=np.float32) / sr
    sig = np.clip(amp * np.sin(2.0 * np.pi * freq * t), -1.0, 1.0)
    stereo = np.stack([sig, sig], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((stereo * 32767).astype("<i2").tobytes())
    return path


def _read_wav_f32(path: Path) -> tuple[np.ndarray, int, int]:
    with wave.open(str(path), "rb") as w:
        sr, ch = w.getframerate(), w.getnchannels()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, ch).astype(np.float32) / 32768.0
    return x, sr, ch


# ---------- 1. TTS adapters registration & security / GPU lock ----------
def test_tts_adapters_registered_as_tts_provider_subclasses(monkeypatch):
    for name, cls in (
        ("kokoro_fastapi", KokoroFastAPITTSAdapter),
        ("chatterbox", ChatterboxTTSAdapter),
        ("f5_tts", F5TTSAdapter),
    ):
        assert name in PROVIDERS
        assert PROVIDERS[name] is cls
        assert issubclass(cls, TTSProvider)
        seg = Segment(id=f"seg-{name}", text="Hello world", shot_id="hook-a", provider=name)
        assert isinstance(provider(seg), cls)

    # Local GPU lock blocks loopback endpoints on all HTTP TTS/Foley adapters while allowing remote HTTPS
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    for adapter in (
        KokoroFastAPITTSAdapter("http://127.0.0.1:8880"),
        KokoroFastAPITTSAdapter("https://localhost:8443"),
        ChatterboxTTSAdapter("http://localhost:8004"),
        F5TTSAdapter("http://127.0.0.1:8005"),
    ):
        errs = " ".join(adapter.errors())
        assert "local GPU is disabled" in errs

    # Remote plain HTTP is refused on all adapters
    for adapter in (
        KokoroFastAPITTSAdapter("http://evil.example.com"),
        ChatterboxTTSAdapter("http://evil.example.com"),
        F5TTSAdapter("http://evil.example.com"),
    ):
        assert "insecure non-local" in " ".join(adapter.errors())

    # Remote HTTPS stays allowed even when local GPU is disabled
    assert KokoroFastAPITTSAdapter("https://tts.example.com").errors() == []
    assert ChatterboxTTSAdapter("https://tts.example.com").errors() == []

    # F5-TTS strictly requires consent_recorded=True even with remote HTTPS
    f5_errs = " ".join(F5TTSAdapter("https://tts.example.com", ref_text="hello").errors())
    assert "consent_recorded=True" in f5_errs


@needs_ffmpeg
def test_tts_adapters_local_gpu_guard_and_fake_server(tmp_path, monkeypatch):
    wav_bytes = _make_mono_wav_bytes(520.0, 0.08, 0.35)

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            n = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(n)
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
        ref = tmp_path / "ref.wav"
        ref.write_bytes(wav_bytes)
        vid = tmp_path / "clip.mp4"
        vid.write_bytes(b"fake")

        # When local GPU is disabled, loopback calls MUST be blocked on all 4 HTTP adapters
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        with pytest.raises(BackendError, match="local GPU is disabled"):
            KokoroFastAPIProvider(base).speak("Hello", tmp_path / "blocked1.wav")
        with pytest.raises(BackendError, match="local GPU is disabled"):
            ChatterboxTTSProvider(base).speak("Hello", tmp_path / "blocked2.wav")
        with pytest.raises(BackendError, match="local GPU is disabled"):
            F5TTSProvider(base).speak("Hello", tmp_path / "blocked3.wav", ref_audio=ref, ref_text="hi", consent_recorded=True)
        with pytest.raises(BackendError, match="local GPU is disabled"):
            MMAudioFoleyAdapter(base).synthesize_foley(vid, "leaves rustle", "leaf", tmp_path / "blocked4.wav")

        # TTSProvider wrappers work end-to-end when local GPU guard is explicitly lifted for loopback test server
        k_out = KokoroFastAPITTSAdapter(base, allow_local_gpu=True).speak("Hello world", tmp_path / "k.wav", voice="af_heart")
        assert isinstance(k_out, Path) and k_out.is_file() and abs(audio_seconds(k_out) - 0.35) < 0.02
        _, sr, ch = _read_wav_f32(k_out)
        assert (sr, ch) == (tts.RATE, 1)

        cb_out = ChatterboxTTSAdapter(base, allow_local_gpu=True).speak("Expressive line", tmp_path / "cb.wav")
        assert isinstance(cb_out, Path) and cb_out.is_file()

        # F5-TTS adapter refuses without consent_recorded=True even when loopback is permitted
        with pytest.raises(BackendError, match="consent_recorded=True"):
            F5TTSAdapter(base, ref_audio=ref, ref_text="hi", consent_recorded=False, allow_local_gpu=True).speak("Hi", tmp_path / "f5_bad.wav")

        # F5-TTS adapter succeeds with explicit consent_recorded=True
        f5_out = F5TTSAdapter(base, ref_audio=ref, ref_text="hi", consent_recorded=True, allow_local_gpu=True).speak("Hi", tmp_path / "f5_ok.wav")
        assert isinstance(f5_out, Path) and f5_out.is_file()
    finally:
        srv.shutdown()
        srv.server_close()


def test_post_audio_never_sends_bearer_token_over_plaintext_http(monkeypatch):
    from reelforge.audio import tts_adapters

    captured: list[tuple[str, dict[str, str]]] = []

    class _FakeResp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            return b"RIFFfakewav"

    def fake_open(req, timeout=120.0):
        captured.append((req.full_url, {k.lower(): v for k, v in req.header_items()}))
        return _FakeResp()

    monkeypatch.setattr(tts_adapters, "_open", fake_open)
    monkeypatch.setenv("REELFORGE_TEST_AUDIO_TOK", "secret-bearer-token")

    tts_adapters._post_audio("http://127.0.0.1:8880/v1/audio/speech", {"input": "hi"}, token_env="REELFORGE_TEST_AUDIO_TOK")
    tts_adapters._post_audio("https://tts.example.com/v1/audio/speech", {"input": "hi"}, token_env="REELFORGE_TEST_AUDIO_TOK")

    assert "authorization" not in captured[0][1]
    assert captured[1][1].get("authorization") == "Bearer secret-bearer-token"


# ---------- 2. Multi-speaker Segment.speaker, resolve_segment_voice, pack_shot_segments ----------
def test_segment_speaker_quiet_invariant_and_resolve_voice():
    assert issubclass(Segment, Quiet) and "speaker" in Segment.NEW
    assert Segment.model_fields["speaker"].default == "" and Segment.model_fields["speaker"].default_factory is None

    plain = Segment(id="s1", text="Hello", shot_id="hook-a", provider="silent")
    assert "speaker" not in plain.model_dump()
    tagged = Segment(id="s2", text="Hello", shot_id="hook-a", provider="silent", speaker="alice")
    assert tagged.model_dump()["speaker"] == "alice"

    chars = (
        Character(id="alice", name="Alice", look="white lab coat", voice="af_bella"),
        Character(id="bob", name="Bob", look="blue jacket", voice="am_adam"),
    )
    chars_map = {c.id: c for c in chars}
    # Explicit segment.voice wins over character voice
    override = Segment(id="s3", text="Hi", shot_id="hook-a", provider="silent", speaker="alice", voice="zf_xiaobei")
    assert resolve_segment_voice(override, chars) == "zf_xiaobei"
    # Empty segment.voice falls back to Character.voice (both tuple and dict)
    assert resolve_segment_voice(tagged, chars) == "af_bella"
    assert resolve_segment_voice(tagged, chars_map) == "af_bella"
    # Unknown speaker or no speaker returns ""
    assert resolve_segment_voice(plain, chars) == ""
    assert resolve_segment_voice(Segment(id="s4", text="Hi", shot_id="hook-a", provider="silent", speaker="nobody"), chars) == ""


def test_pack_shot_segments_sequential_card_extension_and_overflow():
    segs = [
        Segment(id="a", text="First line", shot_id="shot-02", provider="silent", speaker="alice"),
        Segment(id="b", text="Second line", shot_id="shot-02", provider="silent", speaker="bob"),
        Segment(id="c", text="Third line", shot_id="shot-02", provider="silent", speaker="alice"),
    ]
    # At 24fps, gap = max(0.12, 2/24) = 0.12s
    packed = pack_shot_segments(segs, {"a": 1.0, "b": 1.2, "c": 0.9}, shot_start_s=2.0, shot_end_s=6.0, fps=24)
    assert len(packed) == 3
    assert packed[0].audio_start_s == pytest.approx(2.0)
    assert packed[0].audio_end_s == pytest.approx(3.0)
    assert packed[1].audio_start_s == pytest.approx(3.12)
    assert packed[1].audio_end_s == pytest.approx(4.32)
    assert packed[2].audio_start_s == pytest.approx(4.44)
    assert packed[2].audio_end_s == pytest.approx(5.34)
    # card_end_s extends to next_start - 1/fps for non-last, shot_end_s for last
    assert packed[0].card_end_s == pytest.approx(3.12 - 1 / 24)
    assert packed[1].card_end_s == pytest.approx(4.44 - 1 / 24)
    assert packed[2].card_end_s == pytest.approx(6.0)
    assert all(p.card_end_s < nxt.audio_start_s for p, nxt in zip(packed, packed[1:]))

    # Verify Words.cues() HOLD_S=0.25s stays strictly bounded inside each card window
    words = []
    for seg, p in zip(segs, packed):
        words.extend(estimate_words(seg.text, seg.id, p.audio_start_s, p.audio_end_s))
    cues = Words(timing_source="script_estimated", words=tuple(words)).cues()
    assert all(a.end_s <= b.start_s + 1e-6 for a, b in zip(cues, cues[1:]))

    # At 12fps, gap = max(0.12, 2/12) = 1/6 s
    packed_12 = pack_shot_segments(segs[:2], [1.0, 1.0], shot_start_s=0.0, shot_end_s=3.0, fps=12)
    assert packed_12[1].audio_start_s - packed_12[0].audio_end_s == pytest.approx(2 / 12)
    assert packed_12[0].card_end_s == pytest.approx(packed_12[1].audio_start_s - 1 / 12)

    # Overflow rejection reports exact overflow seconds and is both AudioDurationMismatchError & ValueError
    with pytest.raises(AudioDurationMismatchError, match=r"overflow 0\.32 s") as exc_info:
        pack_shot_segments(segs[:2], [2.1, 2.1], shot_start_s=2.0, shot_end_s=6.0, fps=24)
    assert isinstance(exc_info.value, ValueError)

    # Within +0.05s tolerance is accepted and clamped to shot_end_s
    tight = pack_shot_segments(segs[:2], [1.95, 1.96], shot_start_s=0.0, shot_end_s=4.0, fps=24)
    assert tight[-1].audio_end_s == pytest.approx(4.0) and tight[-1].card_end_s == pytest.approx(4.0)
    assert all(p.audio_start_s <= p.audio_end_s <= p.card_end_s for p in tight)

    # Edge case: total <= shot_dur + 0.05, but preceding segment + gap pushes next segment at/past shot_end_s -> MUST reject, never invert
    with pytest.raises(AudioDurationMismatchError, match="at or past shot end"):
        pack_shot_segments(["a", "b"], [3.91, 0.02], shot_start_s=0.0, shot_end_s=4.0, fps=24)
    with pytest.raises(AudioDurationMismatchError, match="at or past shot end"):
        pack_shot_segments(["a", "b"], [3.88, 0.01], shot_start_s=0.0, shot_end_s=4.0, fps=24)


# ---------- 3. timing._voice() multi-speaker same-shot partitioning ----------
def test_timing_allows_multiple_segments_per_shot_and_partitions_proportionally():
    b = brief(voiceover={
        "segments": [
            {"id": "h1", "text": "Hi.", "shot_id": "hook-a", "provider": "silent", "speaker": "alice"},
            {"id": "h2", "text": "This is a substantially longer second reply.", "shot_id": "hook-a", "provider": "silent", "speaker": "bob"},
            {"id": "s2", "text": "Solo line.", "shot_id": "shot-02", "provider": "silent"},
        ]
    })
    t = resolve_timing(b, "A")["A"]
    assert [x.id for x in t.voice] == ["h1", "h2", "s2"]
    h1, h2, s2 = t.voice
    # Single segment on shot-02 keeps exact [shot_a, shot_b] = (2.0, 3.0)
    assert (s2.start_s, s2.end_s) == (2.0, 3.0)
    # Multi-segment on hook-a (0.0..2.0) preserves declared order with gap = 0.12s
    assert h1.start_s == pytest.approx(0.0)
    assert h2.end_s == pytest.approx(2.0)
    assert h2.start_s - h1.end_s == pytest.approx(0.12)
    # Duration ratio matches speech_seconds ratio
    w1, w2 = speech_seconds("Hi.", 1.0), speech_seconds("This is a substantially longer second reply.", 1.0)
    assert (h2.end_s - h2.start_s) / (h1.end_s - h1.start_s) == pytest.approx(w2 / w1, rel=1e-4)

    # True overlap with explicit start_s/end_s still fails
    bad = brief(voiceover={
        "segments": [
            {"id": "a", "text": "One", "start_s": 0.0, "end_s": 2.5, "provider": "silent"},
            {"id": "b", "text": "Two", "shot_id": "shot-02", "provider": "silent"},
        ]
    })
    with pytest.raises(ValueError, match="overlap"):
        resolve_timing(bad, "A")


# ---------- 4. sfx_synth 5 new presets pass audio_realism_gate + existing bit-compatible ----------
@pytest.mark.parametrize("kind", ["chalk_write", "camera_shutter", "anime_impact", "cinematic_riser", "ui_pop"])
@pytest.mark.parametrize("seconds", [0.25, 0.6, 1.2])
def test_new_sfx_presets_pass_audio_realism_gate_and_are_deterministic(tmp_path, kind, seconds):
    a = synthesize_sfx(kind, seconds=seconds, seed=7)
    b = synthesize_sfx(kind, seconds=seconds, seed=7)
    assert np.array_equal(a, b) and len(a) == round(seconds * sfx_synth.RATE)
    assert float(np.max(np.abs(a))) > 1e-4

    res = write_sfx_wav(kind, tmp_path / f"{kind}_{seconds}.wav", seconds=seconds, seed=7, bgm_rms_dbfs=-22.0)
    gate = res["realism_gate"]
    assert gate["verdict"] == "PASS", (kind, seconds, gate)
    assert gate["fails"] == [], (kind, seconds, gate)
    # No >6kHz harshness, and no <80Hz rumble warning for non-impact presets
    if KIND_MATERIAL[kind] != "impact":
        assert gate["warnings"] == [], (kind, seconds, gate)
    assert gate["metrics"]["hf6k_ratio"] <= CEILINGS[KIND_MATERIAL[kind]]["max_hf_ratio"]


def test_existing_sfx_presets_remain_intact_and_deterministic():
    for kind in ("soft_whoosh", "organic_rustle", "warm_sub_pulse", "air_swell"):
        x = synthesize_sfx(kind, seconds=0.5, seed=42)
        y = synthesize_sfx(kind, seconds=0.5, seed=42)
        assert np.array_equal(x, y)
        gate = check_foley(KIND_MATERIAL[kind], samples=x, sr=sfx_synth.RATE, source_name=f"{kind}.wav", bgm_rms_dbfs=-22.0)
        assert gate["verdict"] == "PASS", (kind, gate)


# ---------- 5. audio_master: score moods, ShotFoley/mix_foley, prepare_bed ----------
@needs_ffmpeg
def test_score_neutral_bit_identical_and_all_five_moods(tmp_path):
    cuts, total, fps = [0, 48, 96], 144, 24
    # Reference exact v3.0.0 formula for neutral
    default_wav = score(cuts, total, fps, tmp_path / "default.wav", seed=1)
    neutral_wav = score(cuts, total, fps, tmp_path / "neutral.wav", seed=1, mood="neutral")
    assert default_wav.read_bytes() == neutral_wav.read_bytes()

    # Exact bit-compatibility check against v3.0.0 formula
    n = round(total / fps * audio_master.RATE)
    t = np.arange(n) / audio_master.RATE
    rng = np.random.default_rng(1)
    pad = sum(np.sin(2 * np.pi * f * t + p) * a for f, p, a in ((110, 0, 0.5), (164.81, 1, 0.3), (220, 2, 0.25), (277.18, 3, 0.15)))
    pad *= 0.10 * (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    wide = 0.02 * np.sin(2 * np.pi * 329.63 * t + np.sin(2 * np.pi * 0.4 * t))
    mix = np.stack([pad + wide, pad - wide])
    for c in cuts:
        at = round(c / fps * audio_master.RATE)
        s = np.arange(min(audio_master.RATE, n - at)) / audio_master.RATE
        hit = 0.55 * np.sin(2 * np.pi * (48 * s + 6 * (1 - np.exp(-s * 18)))) * np.exp(-s * 5)
        click = 0.12 * rng.standard_normal(len(s)) * np.exp(-s * 45)
        bell = 0.12 * np.sin(2 * np.pi * 880 * s) * np.exp(-s * 7)
        mix[:, at:at + len(s)] += (hit + click + bell) * np.minimum(1, s * 1500)
    mix *= np.minimum(1, (n - np.arange(n)) / (0.15 * audio_master.RATE))
    expected_pcm = (np.clip(mix.T, -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(neutral_wav), "rb") as w:
        assert w.readframes(w.getnframes()) == expected_pcm

    # All 5 moods are distinct, deterministic, exact duration, and master cleanly to -14 LUFS
    hashes = set()
    for mood in SCORE_MOODS:
        w1 = score(cuts, total, fps, tmp_path / f"{mood}_1.wav", seed=3, mood=mood)
        w2 = score(cuts, total, fps, tmp_path / f"{mood}_2.wav", seed=3, mood=mood)
        assert w1.read_bytes() == w2.read_bytes()
        assert abs(audio_seconds(w1) - 6.0) < 0.01
        hashes.add(sha256_file(w1))
        m = master(w1, tmp_path / f"{mood}_master.wav")
        assert abs(m["lufs"] + 14.0) <= 0.5 and m["true_peak"] <= -1.0
    assert len(hashes) == 5

    with pytest.raises(ValueError, match="unknown score mood"):
        score(cuts, total, fps, tmp_path / "bad.wav", mood="invalid")  # type: ignore[arg-type]


def test_shot_foley_model_and_mix_foley_clamping(tmp_path):
    assert issubclass(ShotFoley, Quiet)
    assert all(f.default_factory is None for f in ShotFoley.model_fields.values())
    with pytest.raises(ValidationError):
        ShotFoley()  # neither kind nor source
    with pytest.raises(ValidationError):
        ShotFoley(kind="chalk_write", source=tmp_path / "x.wav")  # both

    bed = score([0, 48], 72, 24, tmp_path / "bed.wav", seed=0)
    # Create an overly loud external organic stem (-6 dBFS, way above soft_organic -26 dBFS ceiling)
    loud_ext = _write_stereo_tone(tmp_path / "loud_leaf.wav", 700.0, 0.4, amp=0.55)

    cues = [
        ShotFoley(kind="chalk_write", at_s=0.2, seconds=0.5, gain_dbfs=-5.0, shot_id="shot-01"),
        ShotFoley(kind="ui_pop", at_s=1.2, seconds=0.3, shot_id="shot-02"),
        ShotFoley(source=loud_ext, material="soft_organic", at_s=2.0, shot_id="shot-03"),
    ]
    out_wav = tmp_path / "bed_with_foley.wav"
    foley_stem = tmp_path / "foley.wav"
    meta = mix_foley(bed, cues, out_wav, total_s=3.0, fps=24, foley_out=foley_stem)
    assert Path(meta["out"]).is_file() and Path(meta["foley_stem"]).is_file()
    assert meta["cue_count"] == 3 and meta["total_s"] == 3.0 and meta["fps"] == 24
    # Both overly loud cues MUST have been clamped strictly below their material max_rms_dbfs
    assert meta["cues"][0]["clamped"] is True
    assert meta["cues"][2]["clamped"] is True
    for c in meta["cues"]:
        assert c["realism_gate"]["verdict"] == "PASS", c
        assert c["realism_gate"]["metrics"]["active_rms_dbfs"] < c["ceiling_rms_dbfs"]

    # Output has exact duration and differs from bed where foley was mixed
    x_bed, sr, ch = _read_wav_f32(bed)
    x_mix, sr2, ch2 = _read_wav_f32(out_wav)
    assert (sr, ch) == (sr2, ch2) == (48000, 2) and len(x_mix) == 3 * 48000
    assert not np.array_equal(x_bed, x_mix)


@needs_ffmpeg
def test_prepare_bed_loop_crossfade_and_fade_out_with_and_without_voiceover(tmp_path):
    # Short 1.0s bed looped to 3.2s
    short_bed = _write_stereo_tone(tmp_path / "short.wav", 220.0, 1.0, amp=0.35)
    normal = prepare_bed(short_bed, tmp_path / "normal.wav", total_s=3.2, loop=True, fade_out_s=0.6, seamless_loop=False)
    seamless = prepare_bed(short_bed, tmp_path / "seamless.wav", total_s=3.2, loop=True, fade_out_s=0.6, seamless_loop=True)
    assert abs(audio_seconds(normal) - 3.2) < 0.005 and abs(audio_seconds(seamless) - 3.2) < 0.005

    xn, sr, ch = _read_wav_f32(normal)
    xs, _, _ = _read_wav_f32(seamless)
    assert (sr, ch) == (48000, 2)

    # Check loop seam around t = 0.96..1.00s has no discontinuity click (max sample-to-sample jump matches smooth 220Hz wave)
    max_step = float(np.max(np.abs(np.diff(xn[44000:50000, 0]))))
    assert max_step < 0.05

    # Normal fade-out (0.6s): end samples taper to ~0 and RMS at t=2.9..3.1s is clearly quieter than mid-track
    mid_rms = analyze_waveform(xn[sr:2 * sr, 0], sr)["rms_dbfs"]
    tail_normal_rms = analyze_waveform(xn[int(2.9 * sr):int(3.15 * sr), 0], sr)["rms_dbfs"]
    tail_seamless_rms = analyze_waveform(xs[int(2.9 * sr):int(3.15 * sr), 0], sr)["rms_dbfs"]
    assert abs(xn[-1, 0]) < 1e-3 and abs(xs[-1, 0]) < 1e-3 and abs(xs[0, 0]) < 1e-3
    assert tail_normal_rms < mid_rms - 8.0
    # Seamless loop only applies 40ms de-click at end, so t=2.9..3.15s stays near full level!
    assert abs(tail_seamless_rms - mid_rms) < 1.5

    # Works cleanly WITHOUT voiceover (straight into master()) AND WITH voiceover (into duck() + master())
    m_no_vo = master(normal, tmp_path / "master_no_vo.wav")
    assert abs(m_no_vo["lufs"] + 14.0) <= 0.5 and m_no_vo["true_peak"] <= -1.0

    voice = tmp_path / "voice.wav"
    run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "aevalsrc='0.15*sin(2*PI*900*t)*between(t,0.8,2.2)':s=48000", "-t", "3.2", str(voice)])
    ducked = duck(normal, voice, tmp_path / "ducked.wav", 3.2)
    assert ducked["ducked_db"] is not None and ducked["ducked_db"] > 5.0
    m_vo = master(tmp_path / "ducked.wav", tmp_path / "master_vo.wav", max_peak=-2.0)
    assert abs(m_vo["lufs"] + 14.0) <= 0.5 and m_vo["true_peak"] <= -2.0


# ---------- 6. export/bundle.py auto-includes foley.wav when present ----------
@needs_ffmpeg
def test_export_bundle_includes_foley_wav_only_when_present(make_video, tmp_path, capsys):
    demo = json.loads((ROOT / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo |= {"width": 360, "height": 640}
    out = tmp_path / "run"
    pilot = Autopilot(Brief.model_validate(demo), out)
    r = pilot.run()
    tl_path = out / "film_A.timeline.json"
    assert tl_path.is_file(), r["stages"][-1].get("detail")

    # Without foley.wav -> existing bundle behavior unchanged (no foley stem)
    assert "foley" not in found(tl_path)["stems"]
    assert cli.main(["export", str(tl_path), "--out", str(tmp_path / "exp_plain")]) == 0
    rep_plain = json.loads(capsys.readouterr().out)
    assert "foley" not in rep_plain["tracks"] and "bed" in rep_plain["tracks"]

    # Place foley.wav next to timeline/master outputs -> automatically included as exported WAV stem
    dur_s = pilot.total / pilot.b.fps
    _write_stereo_tone(out / "foley.wav", 850.0, dur_s, amp=0.05)
    assert found(tl_path)["stems"]["foley"] == out / "foley.wav"
    assert cli.main(["export", str(tl_path), "--out", str(tmp_path / "exp_foley")]) == 0
    rep_foley = json.loads(capsys.readouterr().out)
    assert rep_foley["tracks"]["foley"] == "audio/foley.wav"
    assert (tmp_path / "exp_foley/audio/foley.wav").is_file()
    assert abs(audio_seconds(tmp_path / "exp_foley/audio/foley.wav") - dur_s) < 0.01

    # Non-autopilot timeline with sibling foley.wav also discovers foley.wav
    plain_dir = tmp_path / "standalone"
    plain_dir.mkdir()
    clip = make_video(moving(24, 64, 36))
    plain_tl = plain_dir / "custom.timeline.json"
    plain_tl.write_text(json.dumps({
        "width": 64, "height": 36, "fps": 24, "total_frames": 24,
        "cuts": [{"id": "c1", "first": 0, "last": 23, "source": str(clip)}],
    }), encoding="utf-8")
    assert found(plain_tl) == {}
    _write_stereo_tone(plain_dir / "foley.wav", 600.0, 1.0, amp=0.05)
    assert found(plain_tl) == {"stems": {"foley": plain_dir / "foley.wav"}}
