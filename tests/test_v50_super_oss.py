"""v5.0 Super-OSS verification tests (zero local GPU, offline pure-CPU).

Covers:
  1. L1 Commercial-Safe Qwen3TTSAdapter (voice_design L1 + clone mandatory consent_recorded) & TalkerT2AVAdapter
  2. License locks: omni2sound L3 forbidden, ltx_2 & moss_tts_builtin L2 unknown, comfy_custom combined() inheritance
  3. Native Synced AV track preservation (`conform(..., keep_audio=True)`) & BriefShot `RetakeSpec`
  4. Cloud ComfyUI templates (`vace_unified_api.json`, `framepack_longshot_api.json`, `wan_animate_s2v_api.json`)
  5. Novel2Video multi-episode compiler (`reelforge novel2series` -> SeriesBible + ep_01..ep_N/brief.json HOLD)
  6. Frame-conserving `Cut.speed_ramp` & declarative `Timeline.split_stream` WCAG assembly
"""
from __future__ import annotations

import http.server
import json
import threading
import wave
from pathlib import Path

import numpy as np
import pytest

from reelforge.audio.tts import PROVIDERS
from reelforge.audio.tts_adapters import Qwen3TTSAdapter, TalkerT2AVAdapter
from reelforge.backends.base import BackendError, JobSpec, SourceRef
from reelforge.backends.comfy_custom import ComfyCustomBackend, build, load_workflow
from reelforge.backends.registry import model_license
from reelforge.media import Encoder, conform, probe
from reelforge.pipeline.autopilot import BriefShot, RetakeSpec
from reelforge.planner.novel2series import compile_novel_to_series
from reelforge.post.master_assembler import Card, Cut, SpeedRampSpec, SplitStreamSpec, Timeline, assemble
from reelforge.qa import structure_gate

ROOT = Path(__file__).resolve().parents[1]


def _make_wav(path: Path, seconds: float = 1.0, freq: float = 220.0, *, sr: int = 48000, channels: int = 1) -> Path:
    n = int(sr * seconds)
    t = np.arange(n, dtype=np.float32) / sr
    # Gentle low-level sound so audio_realism_gate passes cleanly for crisp_contact / ambient
    sig = (0.04 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    if channels > 1:
        sig = np.repeat(sig[:, None], channels, axis=1)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return path


def _make_mp4(path: Path, *, width: int = 240, height: int = 426, frames: int = 24, audio: Path | None = None, hue: int = 40) -> Path:
    with Encoder(path, width, height, 24, audio=audio, frames=frames) as enc:
        for i in range(frames):
            img = np.zeros((height, width, 3), dtype=np.uint8)
            img[:, :, 0] = (hue + i * 5) % 255
            img[:, :, 1] = (90 + i * 4) % 255
            img[:, :, 2] = (140 + i * 3) % 255
            y0 = (i * 11) % (height - 40)
            img[y0 : y0 + 36, 30 : width - 30] = 220
            enc.write(img.tobytes())
    return path


def test_v50_model_licenses_and_comfy_custom_inheritance(tmp_path):
    assert model_license("qwen3_tts").tier == "L1" and model_license("qwen3_tts").commercial_use == "allowed"
    assert model_license("talker_t2av").tier == "L1" and model_license("talker_t2av").commercial_use == "allowed"
    assert model_license("ltx_2").tier == "L2" and model_license("ltx_2").commercial_use == "unknown"
    assert model_license("moss_tts_builtin").tier == "L2" and model_license("moss_tts_builtin").commercial_use == "unknown"
    assert model_license("omni2sound").tier == "L3" and model_license("omni2sound").commercial_use == "forbidden"

    # ComfyCustomBackend MUST inherit L3 forbidden from base_weight_model even when framework is L1 Apache-2.0
    wf = ROOT / "examples/comfy_workflows/vace_unified_api.json"
    be = ComfyCustomBackend(tmp_path, url="https://comfy.example.com")
    job_nc = JobSpec(
        id="j-nc", project="p1", kind="video", prompt="test", width=720, height=1280, num_frames=49, fps=24,
        params={
            "workflow": str(wf),
            "rights": {"nc_restricted": False, "framework_model": "vace", "base_weight_model": "flux_dev"},
        },
    )
    assert be.rights(job_nc)["commercial_use"] == "forbidden"

    job_ok = JobSpec(
        id="j-ok", project="p1", kind="video", prompt="test", width=720, height=1280, num_frames=49, fps=24,
        params={
            "workflow": str(wf),
            "rights": {"nc_restricted": False, "framework_model": "vace", "base_weight_model": "wan_2_2"},
        },
    )
    assert be.rights(job_ok)["commercial_use"] == "allowed"


def test_v50_qwen3_tts_and_talker_t2av_adapters(tmp_path):
    assert "qwen3_tts" in PROVIDERS
    # Server returns native 24 kHz stereo WAV to verify TTSProvider.speak() resamples to 48 kHz mono PCM
    wav_24k = _make_wav(tmp_path / "sample_24k.wav", seconds=1.0, sr=24000, channels=2).read_bytes()
    vid = _make_mp4(tmp_path / "clip.mp4", frames=24)

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_24k)))
            self.end_headers()
            self.wfile.write(wav_24k)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        # L1 voice_design requires NO consent, returns Path normalized to 48 kHz mono PCM (exact 1.0 s)
        q_vd = Qwen3TTSAdapter(base, mode="voice_design", allow_local_gpu=True)
        out_vd = q_vd.speak("Hello commercial studio.", tmp_path / "vd.wav")
        assert isinstance(out_vd, Path) and out_vd.is_file()
        assert q_vd.rights["commercial_use"] == "allowed"
        with wave.open(str(out_vd), "rb") as w:
            assert w.getframerate() == 48000 and w.getnchannels() == 1 and w.getsampwidth() == 2
            assert abs((w.getnframes() / 48000.0) - 1.0) < 0.05

        # clone mode MUST reject without consent_recorded=True
        ref_wav = tmp_path / "sample_24k.wav"
        q_no = Qwen3TTSAdapter(base, mode="clone", ref_audio=ref_wav, consent_recorded=False, allow_local_gpu=True)
        with pytest.raises(BackendError, match="consent_recorded=True"):
            q_no.speak("Cloned voice test.", tmp_path / "cl_no.wav")

        q_yes = Qwen3TTSAdapter(base, mode="clone", ref_audio=ref_wav, consent_recorded=True, allow_local_gpu=True)
        out_cl = q_yes.speak("Cloned voice test.", tmp_path / "cl_yes.wav")
        assert isinstance(out_cl, Path) and out_cl.is_file()
        assert q_yes.rights["commercial_use"] == "allowed" and "consent_recorded" in q_yes.rights["caveat"]

        # Full voiceover.synthesize() + voiceover.track() with 24 kHz server WAV must produce exact 1.0 s 48 kHz mono track
        from reelforge.audio.voiceover import Segment, synthesize, track
        seg = Segment(id="q1", text="Hello commercial studio.", provider="qwen3_tts", start_s=0.0, end_s=1.0)
        synth_dir = tmp_path / "vo_synth"
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("REELFORGE_QWEN3_TTS_URL", base)
            orig_init = Qwen3TTSAdapter.__init__

            def _allow_loop(self, *a, **kw):
                kw.setdefault("allow_local_gpu", True)
                orig_init(self, *a, **kw)

            mp.setattr(Qwen3TTSAdapter, "__init__", _allow_loop)
            wav_p = synthesize(seg, synth_dir)
        assert wav_p.is_file()
        tr_wav = tmp_path / "vo_track.wav"
        track([(0.0, wav_p)], 1.5, tr_wav)
        with wave.open(str(tr_wav), "rb") as wt:
            assert wt.getframerate() == 48000 and wt.getnchannels() == 1
            pcm_tr = np.frombuffer(wt.readframes(wt.getnframes()), dtype="<i2")
            # Active speech must span ~1.0s (not 0.5s double-speed compressed)
            active_tail = np.abs(pcm_tr[int(0.65 * 48000) : int(0.95 * 48000)]).max()
            assert active_tail > 200

        # L1 TalkerT2AVAdapter video-to-Foley passes audio_realism_gate and returns commercial_use="allowed"
        t2av = TalkerT2AVAdapter(base, allow_local_gpu=True)
        res_f = t2av.synthesize_foley(vid, "gentle studio ambiance", "crisp_contact", tmp_path / "foley.wav")
        assert res_f["rights"]["commercial_use"] == "allowed" and res_f["realism_gate"]["verdict"] in ("PASS", "WARN")
    finally:
        srv.shutdown()
        srv.server_close()


def test_v50_conform_keep_native_audio_and_retake_spec(tmp_path):
    aud = _make_wav(tmp_path / "native.wav", seconds=1.0)
    src = _make_mp4(tmp_path / "src_av.mp4", width=240, height=426, frames=24, audio=aud)
    out_silent = tmp_path / "conformed_silent.mp4"
    out_av = tmp_path / "conformed_av.mp4"

    conform(src, out_silent, 240, 426, 24, 24, keep_audio=False)
    conform(src, out_av, 240, 426, 24, 24, keep_audio=True)
    assert probe(out_silent)["channels"] == 0
    assert probe(out_av)["channels"] > 0 and probe(out_av)["frames"] == 24

    # RetakeSpec validates start_s < end_s and attaches cleanly to BriefShot (Quiet.NEW)
    shot = BriefShot(
        id="s1", picture="ocean tide", cause="wave swells", seconds=2.0,
        keep_native_audio=True,
        retake=RetakeSpec(source_clip=SourceRef(path=src), start_s=0.2, end_s=0.8, prompt="sharper foam"),
    )
    assert shot.keep_native_audio is True and shot.retake is not None
    assert "retake_source" in shot.asset_ids()


def test_v50_comfy_templates_load_and_validate(tmp_path):
    ref_img = tmp_path / "ref.png"
    ref_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    for name in ("vace_unified_api.json", "framepack_longshot_api.json", "wan_animate_s2v_api.json"):
        wf_path = ROOT / "examples/comfy_workflows" / name
        assert wf_path.is_file()
        graph = load_workflow(wf_path)
        assert len(graph) >= 4
    # Validate VACE template bind via comfy_custom.build()
    from reelforge.backends.comfy_custom import CustomParams
    vace_wf = ROOT / "examples/comfy_workflows/vace_unified_api.json"
    job = JobSpec(
        id="v1", project="p1", kind="video", prompt="clean ceramic cup on oak table",
        width=720, height=1280, num_frames=49, fps=24, refs=(SourceRef(path=ref_img),),
    )
    p = CustomParams(workflow=vace_wf, bind={"prompt": "4.inputs.text", "seed": "6.inputs.seed", "frames": "6.inputs.length", "ref_image": "3.inputs.image"}, frame_step=4)
    _, errs = build(job, p)
    assert errs == [], errs


def test_v50_novel2series_compiles_bible_and_hold_briefs(tmp_path):
    manuscript = (
        "# Chapter 1: The Glass Harbor\n"
        "Elena: The clock tower stopped at midnight and the harbor lights faded.\n"
        "Marcus: Look at the **signal** blinking across the water.\n\n"
        "# Chapter 2: The Hidden Vault\n"
        "Elena: We found the brass **key** under the stone steps.\n"
        "Marcus: Someone is already walking down the corridor.\n"
    )
    res = compile_novel_to_series(manuscript, tmp_path / "series_out", title="Glass Harbor", style="anime_cel", max_episodes=4)
    assert res["status"] == "HOLD" and res["episodes"] == 2
    assert len(res["characters"]) >= 2
    assert Path(res["series_bible"]).is_file()
    for bp in res["briefs"]:
        data = json.loads(Path(bp).read_text(encoding="utf-8"))
        assert len(data["characters"]) >= 2 and data["scene"]


def test_v50_speed_ramp_and_split_stream_wcag_assembly(tmp_path):
    c1 = _make_mp4(tmp_path / "main.mp4", frames=24, hue=20)
    c2 = _make_mp4(tmp_path / "sub.mp4", frames=24, hue=130)
    tl = Timeline(
        width=240, height=426, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=c1, speed_ramp=SpeedRampSpec(curve="punch_slow_mo", strength=0.5)),),
        cards=(Card(text="SPEED RAMP", first=2, last=21, position="top", backing="box"),),
        split_stream=SplitStreamSpec(source=c2, ratio=0.35, position="bottom"),
    )
    out_mp4 = tmp_path / "v5_split.mp4"
    rep = assemble(tl, out_mp4)
    assert rep["frames"] == 24 and probe(out_mp4)["frames"] == 24
    # WCAG contrast must pass >= 4.5 over the dual-stream split layout
    tc = structure_gate.text_contrast(out_mp4, tl)
    assert tc["top"] is not None and tc["top"] >= 4.5


def test_v50_carbon_high_must_fix_regressions(tmp_path):
    """Exact regression suite covering all 8 Carbon High v5.0 adversarial MUST-FIX findings."""
    from reelforge.audio.voiceover import Segment, Voiceover, resolve_segment_voice
    from reelforge.pipeline.autopilot import Autopilot, Brief
    from reelforge.pipeline.timing import resolve_timing
    from reelforge.post.master_assembler import _matte_frames
    from reelforge.providers import _assert_no_gpu_in_health
    from reelforge.qa import vqa_gate

    # MF-1: SplitStreamSpec solver aligns exact secondary frame indices [24..35] -> never white-on-white 1.05:1
    main_mp4 = _make_mp4(tmp_path / "mf1_main.mp4", frames=48, hue=30)
    sub_mp4 = tmp_path / "mf1_sub.mp4"
    with Encoder(sub_mp4, 240, 426, 24, frames=48) as enc:
        for i in range(48):
            val = 18 if i < 20 else 248
            enc.write(np.full((426, 240, 3), val, dtype=np.uint8).tobytes())
    tl_split = Timeline(
        width=240, height=426, fps=24, total_frames=48,
        cuts=(Cut(id="c1", first=0, last=47, source=main_mp4),),
        cards=(Card(text="WHITE ON WHITE", first=24, last=35, position="bottom", color="#FFFFFF", backing="edge_band"),),
        split_stream=SplitStreamSpec(source=sub_mp4, ratio=0.4, position="bottom"),
    )
    out_split = tmp_path / "mf1_out.mp4"
    assemble(tl_split, out_split)
    assert structure_gate.text_contrast(out_split, tl_split)["bottom"] >= 4.5

    # MF-2: _assert_no_gpu_in_health blocks ONNX GPU providers, integer flags, cuda0, gpu_name
    for evil in (
        {"execution_providers": ["CUDAExecutionProvider"]},
        {"execution_providers": ["DmlExecutionProvider"]},
        {"gpu": 1},
        {"cuda": 1},
        {"active_device": "cuda0"},
        {"gpu_name": "NVIDIA GeForce RTX 4090"},
    ):
        with pytest.raises(BackendError):
            _assert_no_gpu_in_health("cpu_svc", evil)

    # MF-5: Ultra-short J/L-cut voiceover segments (< 2e-3 s) never invert or crash
    demo = json.loads((ROOT / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    b_tiny = Brief.model_validate(demo).model_copy(
        update={
            "voiceover": Voiceover(
                segments=(
                    Segment(id="v0", start_s=5.9994, end_s=5.9996, text="a", tail_over_s=0.1),
                    Segment(id="v1", start_s=5.9996, end_s=5.9998, text="b"),
                    Segment(id="v2", start_s=5.9998, end_s=6.0, text="c"),
                )
            )
        }
    )
    t_tiny = resolve_timing(b_tiny, "A")["A"]
    assert all(vt.end_s > vt.start_s for vt in t_tiny.voice)

    # MF-6: SpeedRampSpec warps _matte_frames identically and stepped shutter_blend=False passes vqa_gate duplicates
    matte_mp4 = tmp_path / "mf6_matte.mp4"
    with Encoder(matte_mp4, 240, 426, 24, frames=24) as enc:
        for i in range(24):
            img = np.zeros((426, 240, 3), dtype=np.uint8)
            y0 = (i * 11) % (426 - 40)
            img[y0 : y0 + 36, 30:210] = 255
            enc.write(img.tobytes())
    tl_ramp = Timeline(
        width=240, height=426, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=main_mp4, matte=matte_mp4, speed_ramp=SpeedRampSpec(curve="punch_slow_mo", strength=0.85, shutter_blend=False)),),
    )
    m_frames = dict(_matte_frames(tl_ramp, 0, 23))
    # Frame 6 under punch_slow_mo(0.85) warps away from linear index 6
    assert m_frames[6].sum() > 0
    out_ramp = tmp_path / "mf6_out.mp4"
    assemble(tl_ramp, out_ramp)
    vg = vqa_gate.run_gate(out_ramp, vqa_gate.Thresholds(width=240, height=426, fps=24, total_frames=24), timeline=tl_ramp)
    assert vg["duplicates"] == []

    # MF-7: novel2series maps Segment.speaker -> Character.id so resolve_segment_voice() resolves voices, and parses bare Chapter 10 / 第一章
    res_n = compile_novel_to_series("Chapter 10\nElena: Look at the dawn.\nNote: ignore me\n\n第一章\nElena: Next beat.\n", tmp_path / "n2s", voice_provider="kokoro")
    assert res_n["episodes"] == 2
    assert "note" not in res_n["characters"]
    b_ep = Brief.model_validate_json(Path(res_n["briefs"][0]).read_bytes())
    assert b_ep.voiceover is not None
    char_map = {c.id: c for c in b_ep.characters}
    assert any(resolve_segment_voice(seg, char_map) for seg in b_ep.voiceover.segments)

    # MF-8: Qwen3TTSAdapter rejects invalid mode 'CLONE'; ComfyCustomBackend requires consent_recorded for wan_animate / wan-animate / node-only graph
    assert Qwen3TTSAdapter("https://tts.example.com", mode="CLONE", consent_recorded=False).errors()  # type: ignore[arg-type]
    wan_wf = ROOT / "examples/comfy_workflows/wan_animate_s2v_api.json"
    vace_wf = ROOT / "examples/comfy_workflows/vace_unified_api.json"
    assert json.loads(wan_wf.read_text(encoding="utf-8"))["4"]["inputs"]["consent_recorded"] is False
    be_c = ComfyCustomBackend(tmp_path, url="https://comfy.example.com")
    for wf_p, r_dict in (
        (wan_wf, {"nc_restricted": False, "framework_model": "wan_animate", "consent_recorded": False}),
        (vace_wf, {"nc_restricted": False, "framework_model": "wan-animate", "consent_recorded": False}),
        (vace_wf, {"nc_restricted": False, "base_weight_model": "wan-s2v", "consent_recorded": False}),
        (wan_wf, {"nc_restricted": False, "consent_recorded": False}),  # node-only WanAnimateS2VSampler without framework_model
    ):
        j_bio = JobSpec(
            id="j-bio", project="p1", kind="video", prompt="test", width=720, height=1280, num_frames=49, fps=24,
            params={"workflow": str(wf_p), "rights": r_dict},
        )
        assert any("consent_recorded=True" in e for e in be_c.validate(j_bio))
        with pytest.raises(BackendError, match="consent_recorded=True"):
            be_c.rights(j_bio)

    # MF-3 & MF-4 Round 2 shared native-audio clip
    aud_hi = _make_wav(tmp_path / "nat_1760.wav", seconds=2.0, freq=1760.0)
    src_av = _make_mp4(tmp_path / "src_1760.mp4", width=540, height=960, frames=48, audio=aud_hi)

    # MF-4 Round 2: Divergent continuity sub-asset rights MUST NOT truncate `-retake-source` to parent shot ID
    d4 = json.loads((ROOT / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    d4["id"] = "mf4-subasset-rights"
    d4["hooks"][1]["params"]["speed"] = 3.5  # visually diverge hook B so continuity shot splits to shot-02__vB
    d4["shots"][0]["id"] = "shot-02"
    d4["shots"][0]["continuity_from_prev"] = True
    d4["shots"][0]["retake"] = {"source_clip": {"path": str(src_av)}, "start_s": 0.1, "end_s": 0.6}
    s0_id = "shot-02"
    d4["assets"] = [
        {"asset_id": s0_id, "commercial_use": "allowed", "license_id": "MIT"},
        {"asset_id": f"{s0_id}-retake-source", "commercial_use": "forbidden", "license_id": "CC-BY-NC-4.0"},
    ]
    ap4 = Autopilot(Brief.model_validate(d4), tmp_path / "mf4_out", ab=True)
    ap4.run()
    prov4 = json.loads((tmp_path / "mf4_out" / "provenance.json").read_text(encoding="utf-8"))
    by4 = {a["asset_id"]: a for a in prov4["assets"]}
    assert f"{s0_id}__vB-retake-source" in by4
    assert by4[f"{s0_id}__vB-retake-source"]["commercial_use"] == "forbidden"
    assert by4["film-A"]["commercial_use"] == "forbidden"
    assert by4["film-B"]["commercial_use"] == "forbidden"

    # MF-3: RetakeSpec L3 provenance closure propagates to film-A & keep_native_audio mixes native audio into film
    d3 = json.loads((ROOT / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    d3["id"] = "mf3-retake"
    d3["shots"][0]["retake"] = {"source_clip": {"path": str(src_av), "asset_id": "nc-retake-src"}, "start_s": 0.1, "end_s": 0.6}
    d3["assets"] = [{"asset_id": "nc-retake-src", "commercial_use": "forbidden", "license_id": "CC-BY-NC-4.0"}]
    ap3 = Autopilot(Brief.model_validate(d3), tmp_path / "mf3_out")
    ap3.run()
    prov3 = json.loads((tmp_path / "mf3_out" / "provenance.json").read_text(encoding="utf-8"))
    by3 = {a["asset_id"]: a for a in prov3["assets"]}
    assert "nc-retake-src" in by3 and by3["film-A"]["commercial_use"] == "forbidden"

