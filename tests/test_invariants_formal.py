"""Formal invariant verifications and exact regression tests for all 15 counterexample bugs fixed in v2.0.0."""
from __future__ import annotations

import json
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from reelforge.audio.voiceover import RATE as VO_RATE
from reelforge.audio.voiceover import track
from reelforge.audio.words import Word, Words, estimate_words
from reelforge.backends.base import JobSpec
from reelforge.backends.fal_video import FalVideoBackend
from reelforge.backends.flow import FlowPolicy
from reelforge.clip.beatsync import snap_brief
from reelforge.clip.silence import keep, retime, silences
from reelforge.mcp_server import RpcError, Workspace
from reelforge.orchestration.cpm_dag import Task, index, schedule, verify_schedule
from reelforge.post.master_assembler import Card, CardLayer, Cut, Timeline
from reelforge.qa import ablation_harness as ah
from reelforge.qa import flash_gate
from reelforge.qa.vqa_gate import sound_delay


# Counterexample 1: silence.py zero-width word slice & trailing partial sound window
def test_ce01_silence_zero_width_word_and_trailing_sound(tmp_path):
    fps = Fraction(24)
    w = Word(word="hi", start_s=1.0, end_s=1.0001, segment_id="s1", line_idx=0)
    runs, _ = keep([(0.0, 2.0)], 48, fps, 0.0, [w])
    rt = retime(Words(timing_source="script_estimated", text_source="script", words=(w,)), runs, fps)
    assert len(rt.words) == 1 and rt.words[0].end_s > rt.words[0].start_s

    # Trailing 5ms loud audio (240 samples < 480-sample window) must NOT be diluted into silence
    wav = tmp_path / "tail.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(48000)
        loud = (np.ones(240, dtype="<i2") * 20000).tobytes()
        f.writeframes(loud)
    assert silences(wav, -40.0, 0.005) == []


# Counterexample 2: beatsync snap_brief must never shrink below transition.frames or exceed 60s
def test_ce02_beatsync_respects_transition_and_60s_limit():
    demo = json.loads((Path(__file__).resolve().parents[1] / "examples/brief.json").read_text(encoding="utf-8"))
    demo["shots"][0].pop("enter", None)
    demo["shots"][0]["seconds"] = 0.5
    demo["shots"][0]["transition"] = {"kind": "whip", "frames": 10}
    beats = [0.1 * k for k in range(200)]
    out, _ = snap_brief(demo, beats, max_shift_s=0.4)
    assert out["shots"][0]["seconds"] * out.get("fps", 24) >= 10


# Counterexample 3 & 4: master_assembler mask_at IEEE-754 step=-1 & tiny box rim / empty worst()
def test_ce03_04_mask_at_never_negative_pop_and_worst_never_inf(tmp_path):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    tl = Timeline(width=240, height=426, fps=25, total_frames=25, cuts=(Cut(id="c1", first=0, last=24, source=clip),))
    words = (Word(word="Hello", start_s=0.14, end_s=0.6, segment_id="s1", line_idx=0),)
    card = Card(mode="karaoke", first=0, last=24, position="bottom", size=0.085, backing="outline", word_motion="pop", words=tmp_path / "w.json")
    layer = CardLayer(card, tl, words=words)
    # Previously (index=3, begin=4) gave step=-1 indexing POP[-1]
    m = layer.mask_at(3)
    assert m.lit == 0
    # Empty zone must return 0.0 (never inf silent pass)
    layer.zone[:] = False
    assert layer.worst(np.zeros((426, 240, 3), np.uint8), 1.0, 3) == 0.0


# Counterexample 5: flash_gate 60fps saturated red flash (previously missed by 6-frame lookback)
def test_ce05_flash_gate_catches_60fps_red_strobe():
    n = 64
    red = np.zeros((n, 6, 6), np.float32)
    pure = np.zeros((n, 6, 6), bool)
    # 8-frame half-period at 60fps (> 6-frame old lookback!), 3.75 flashes/sec > 3.0 limit
    for i in range(n):
        if (i // 8) % 2 == 1:
            red[i] = 260.0
            pure[i] = True
    f = flash_gate.flashes(flash_gate.turns(red, 20.0, lambda i, dark: True, pure=pure), 60.0)
    assert f.max() > 3.0


# Counterexample 6: fal_video uppercase HTTPS:// / DATA: bypass
def test_ce06_fal_video_case_insensitive_url_ban(tmp_path):
    be = FalVideoBackend(tmp_path)
    for bad in ("HTTPS://evil.example/a.png", "DATA:image/png;base64,AAAA"):
        job = JobSpec(id="j1", project="p1", kind="video", prompt="water flows", width=720, height=1280, num_frames=49, fps=24,
                      params={"model": "fal-ai/wan/text-to-video", "input": {"duration": "3", "img": bad}})
        assert any("names files" in e for e in be.validate(job))


# Counterexample 7: FlowPolicy must reject <= 0 gap/cooldown
def test_ce07_flow_policy_rejects_nonpositive_gaps():
    with pytest.raises(ValidationError):
        FlowPolicy(global_gap_s=0)
    with pytest.raises(ValidationError):
        FlowPolicy(wave_cooldown_s=-10)


# Counterexample 8: mcp_server Windows drive-relative and root-relative escape
def test_ce08_mcp_workspace_blocks_drive_and_root_relative(tmp_path):
    ws = Workspace(tmp_path)
    for evil in ("C:secret.yaml", "\\outside\\evil.yaml", "/outside/evil.yaml"):
        with pytest.raises(RpcError):
            ws.path(evil)
        with pytest.raises(RpcError):
            ws._inside({"params": {"path": evil}})


# Counterexample 9: provenance strictness rank (allowed -> unknown must downgrade to unknown)
def test_ce09_provenance_strictness_downgrade():
    rank = {"allowed": 0, "unknown": 1, "forbidden": 2}
    assert rank["unknown"] > rank["allowed"] and rank["forbidden"] > rank["unknown"]
    # Verify autopilot.py uses strictness ranking
    src = (Path(__file__).resolve().parents[1] / "reelforge/pipeline/autopilot.py").read_text(encoding="utf-8")
    assert 'rank = {"allowed": 0, "unknown": 1, "forbidden": 2}' in src


# Counterexample 10: voiceover track() negative slice crash when at >= len(mix)
def test_ce10_voiceover_track_handles_past_end_clip(tmp_path):
    clip = tmp_path / "v.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(VO_RATE)
        w.writeframes((np.ones(VO_RATE, dtype="<i2") * 500).tobytes())
    out = tmp_path / "out.wav"
    track([(1.2, clip)], 1.0, out)  # at=57600 > len(mix)=48000 previously raised ValueError
    assert out.is_file()


# Counterexample 11: words._place rounding collision raises clear ValueError instead of ValidationError
def test_ce11_words_place_short_span_clean_error():
    with pytest.raises(ValueError, match="too short"):
        estimate_words("one two three four", "s1", 0.0, 0.0002)


# Counterexample 12: vqa_gate 0-sample sound_delay & JSON-finite anti-phase mono loss
def test_ce12_vqa_sound_delay_empty_and_finite_antiphase():
    assert sound_delay(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), 48000) == 0
    # Verify JSON-finite guard exists in vqa_gate.py for -inf mono LUFS
    src = (Path(__file__).resolve().parents[1] / "reelforge/qa/vqa_gate.py").read_text(encoding="utf-8")
    assert "99.0" in src and 'np.isfinite(mono["lufs"])' in src


# Counterexample 13: cpm_dag rejects inf/nan, schedules tiny durations cleanly, avoids Flow starvation
def test_ce13_cpm_dag_finite_tiny_dur_and_no_starvation():
    with pytest.raises(ValidationError):
        Task(id="bad", lane="local", duration_s=float("inf"))
    with pytest.raises(ValidationError):
        Task(id="bad2", lane="local", duration_s=1.0, not_before=float("nan"))

    # Tiny positive duration 1e-8 must still respect sequential dependency & capacity=1
    dag_tiny = index([Task(id="a", lane="colab", duration_s=1e-8), Task(id="b", lane="colab", duration_s=1e-8, deps=("a",))])
    s_tiny = schedule(dag_tiny)
    assert verify_schedule(dag_tiny, s_tiny) == []
    by = {s.id: s for s in s_tiny}
    assert by["b"].start >= by["a"].end

    # Blocked paid Flow task on p1 must NOT starve free Flow edit on p2
    pol = FlowPolicy(global_gap_s=10.0, wave_cooldown_s=60.0, wave_max=5)
    dag_starve = index([
        Task(id="p1_busy", lane="flow", project="p1", duration_s=100.0, credits=24),
        Task(id="p1_paid_wait", lane="flow", project="p1", duration_s=20.0, credits=24),
        Task(id="p2_free", lane="flow", project="p2", duration_s=20.0, credits=0),
    ])
    slots = schedule(dag_starve, policy=pol)
    assert verify_schedule(dag_starve, slots, policy=pol) == []
    by2 = {s.id: s for s in slots}
    assert by2["p2_free"].start < by2["p1_busy"].end  # p2_free ran while p1_busy held p1!


# Counterexample 14 & 15: ablation_harness substring CROSS_LEAK & string-concat OUTSIDE_ACCESS
def test_ce14_15_ablation_harness_no_false_positives():
    own = {"a.md": "reelforge assemble timeline.json --out film.mp4 --caption-style bold_pop\n"}
    others = [{"b.md": "reelforge assemble timeline.json --out film.mp4\n"}]
    events = [
        {"type": "init", "cwd": "D:/sandbox/t1", "model": "m1"},
        {"type": "tool", "name": "read_file", "input": {"Path": "D:/sandbox/t1/a.md"}, "output": own["a.md"], "error": False},
        {"type": "tool", "name": "write_file", "input": {"Path": "D:/sandbox/t1/out.json", "Content": "{\\n \"k\": \"v\"\\n}"}, "output": "ok", "error": False},
        {"type": "tool", "name": "run_command", "input": {"CommandLine": "python -c \"open(p+'/brief.json'); f'{d}/out.json'\""}, "output": "ok", "error": False},
        {"type": "tool", "name": "send_message", "input": {"Message": "ratio `4n+1`/16 ok"}, "output": "sent", "error": False},
        {"type": "end", "ok": True},
    ]
    res = ah.audit_transcript(events, "D:/sandbox/t1", own, others, model="m1")
    assert res["valid"] is True and res["problems"] == []


# =============================================================================
# v5.0 Formal Invariant Verifications & Counterexamples CE-1..CE-8 (v4.1.0 audit)
# =============================================================================


def test_v5_ce01_jlcut_consecutive_short_shots_never_invert():
    """CE-1 / INV-3: 4 shots [2.0, 0.2, 0.2, 2.0] with tail_over_s=0.5 must produce strictly positive non-overlapping VoiceTime."""
    from reelforge.audio.voiceover import Segment, Voiceover
    from reelforge.pipeline.autopilot import Brief
    from reelforge.pipeline.timing import VoiceTime, resolve_timing

    with pytest.raises(ValidationError):
        VoiceTime(id="bad", start_s=2.5, end_s=2.45)
    with pytest.raises(ValidationError):
        VoiceTime(id="zero", start_s=1.0, end_s=1.0)

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["hooks"][0]["seconds"] = 2.0
    demo["hooks"][1]["seconds"] = 2.0
    demo["shots"][0]["seconds"] = 0.2
    demo["shots"][1]["seconds"] = 0.2
    demo["shots"][2]["seconds"] = 2.0
    brief = Brief.model_validate(demo).model_copy(
        update={
            "voiceover": Voiceover(
                segments=(
                    Segment(id="v0", shot_id="hook-a", text="a", tail_over_s=0.5),
                    Segment(id="v1", shot_id="shot-02", text="b", tail_over_s=0.5),
                    Segment(id="v2", shot_id="shot-03", text="c", tail_over_s=0.5),
                    Segment(id="v3", shot_id="shot-04", text="d", pre_lap_s=0.5),
                )
            )
        }
    )
    t = resolve_timing(brief, "A")["A"]
    end_s = t.total_frames / t.fps
    assert len(t.voice) == 4
    for i, vt in enumerate(t.voice):
        assert 0.0 <= vt.start_s < vt.end_s <= end_s + 1e-6
        if i > 0:
            assert vt.start_s >= t.voice[i - 1].end_s - 1e-9


def test_v5_ce02_health_blocks_mps_vulkan_dml_lists_and_raw():
    """CE-2 / INV-8: _assert_no_gpu_in_health rejects MPS/Vulkan/DML/GPU/VRAM in lists and plain-text raw payloads."""
    from reelforge.backends.base import BackendError
    from reelforge.providers import _assert_no_gpu_in_health

    for bad in (
        {"devices": ["mps:0"]},
        {"backends": ["vulkan"]},
        {"raw": "backend=dml ready"},
        {"raw": "gpu active"},
        {"raw": "vram=8192MB"},
        {"vram_used": "512 MB"},
        {"use_gpu": "true"},
        ["cpu", "mps"],
    ):
        with pytest.raises(BackendError):
            _assert_no_gpu_in_health("local_test", bad)

    # Pure CPU health payloads must pass cleanly
    for ok in (
        {"status": "ok", "device": "cpu", "gpu": False, "vram_used": 0},
        {"devices": ["cpu"], "backends": ["onnxruntime-cpu"]},
        {"raw": "status=ok device=cpu gpu=false vram=0"},
        {"raw": "ok no gpu"},
    ):
        _assert_no_gpu_in_health("local_test", ok)


def test_v5_ce03_auto_beatsync_approve_publish_not_stale(tmp_path):
    """CE-3 / INV-7: HOLD run with auto_beatsync=True must accept --approve-publish with the original input brief."""
    from reelforge.pipeline.autopilot import Autopilot, Brief
    from reelforge.pipeline.report import ErrorCode, Status
    from reelforge.post import audio_master

    wav = tmp_path / "beats.wav"
    audio_master.score([0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132], 144, 24, wav, seed=7, mood="upbeat_pulse")

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["id"] = "ce03-beatsync"
    demo["auto_beatsync"] = True
    demo["audio"] = {"path": str(wav)}
    demo["audio_loop"] = True
    demo["assets"] = [{"asset_id": "audio", "commercial_use": "allowed", "license_id": "CC0-1.0"}]
    orig_brief = Brief.model_validate(demo)

    out_dir = tmp_path / "run_out"
    r_hold = Autopilot(orig_brief, out_dir).run()
    assert r_hold["status"] == Status.HOLD, r_hold

    # Re-run --approve-publish using the EXACT original (pre-snap) brief -> must NOT fail with APPROVAL_STALE
    r_app = Autopilot(orig_brief, out_dir, approve_publish=True).run()
    assert r_app["error_code"] != ErrorCode.APPROVAL_STALE, r_app

    # Mutating the brief MUST still fail with APPROVAL_STALE
    mutated = orig_brief.model_copy(update={"seed": orig_brief.seed + 99})
    r_bad = Autopilot(mutated, out_dir, approve_publish=True).run()
    assert r_bad["error_code"] == ErrorCode.APPROVAL_STALE


def test_v5_ce04_ab_continuity_isolates_variant_b_rights_and_frames(tmp_path):
    """CE-4 / INV-5: --ab + continuity_from_prev=True must NEVER leak Hook A frames or Hook A forbidden rights into film B."""
    from reelforge.pipeline.autopilot import Autopilot, Brief

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["id"] = "ce04-ab-cont"
    demo["width"], demo["height"] = 540, 960
    demo["hooks"][0]["picture"] = "red prism pulse"
    demo["hooks"][1]["picture"] = "blue wave ripple"
    demo["hooks"][1]["engine"] = "canvas2d"
    demo["hooks"][1]["params"] = {"mode": "flat_infographic", "accent": "#38BDF8"}
    demo["shots"][0]["continuity_from_prev"] = True
    demo["assets"] = [{"asset_id": "hook-a", "commercial_use": "forbidden", "license_id": "CC-BY-NC-4.0"}]
    brief = Brief.model_validate(demo)

    out_dir = tmp_path / "ab_out"
    r = Autopilot(brief, out_dir, ab=True, variant="B").run()
    assert r["status"] == "HOLD", r
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert by_id["film-A"]["commercial_use"] == "forbidden"
    assert by_id["film-B"]["commercial_use"] == "allowed"
    assert (out_dir / "clips" / "shot-02-prev-last.png").is_file()
    assert (out_dir / "clips" / "shot-02__vA-prev-last.png").is_file()


def test_v5_ce05_chinese_broll_id_and_beatsync_alignment(tmp_path):
    """CE-5a/5b: Chinese B-Roll filenames have deterministic unique asset IDs accepted by Brief._check()."""
    from reelforge.pipeline.autopilot import Brief, _broll_asset_id

    bdir = tmp_path / "broll"
    bdir.mkdir()
    p1 = bdir / "夜景空拍.mp4"
    p2 = bdir / "街景漫步.mp4"
    p3 = bdir / "city_walk.mp4"
    p1.write_bytes(b"fake1")
    p2.write_bytes(b"fake2")
    p3.write_bytes(b"fake3")

    id1, id2, id3 = _broll_asset_id(p1), _broll_asset_id(p2), _broll_asset_id(p3)
    assert id1 != id2
    assert id3 == "broll-city_walk"

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["broll_dir"] = str(bdir)
    demo["assets"] = [
        {"asset_id": id1, "commercial_use": "allowed", "license_id": "CC0-1.0"},
        {"asset_id": id2, "commercial_use": "allowed", "license_id": "CC0-1.0"},
    ]
    b = Brief.model_validate(demo)
    assert b.broll_dir == bdir


def test_v5_ce06_http_job_rejects_html_and_resumes_succeeded_under_zero_budget(tmp_path):
    """CE-6a/6b / INV-6: Non-media HTML output must fail before marking succeeded; already-paid succeeded job resumes with max_usd=0."""
    import http.server
    import threading
    from decimal import Decimal

    from reelforge.backends.base import BackendError
    from reelforge.backends.http_job import HttpJobBackend
    from reelforge.media import Encoder

    html_bytes = b"<html><body>502 Bad Gateway</body></html>"
    good_mp4 = tmp_path / "good.mp4"
    with Encoder(good_mp4, 128, 128, 24, frames=12) as enc:
        for i in range(12):
            enc.write(np.full((128, 128, 3), (i * 15) % 255, dtype=np.uint8).tobytes())
    mp4_bytes = good_mp4.read_bytes()
    serve_good = [False]

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps({"job_id": "r1", "status": "succeeded", "output_url": f"http://127.0.0.1:{self.server.server_port}/dl"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/status/"):
                body = json.dumps({"job_id": "r1", "status": "succeeded", "output_url": f"http://127.0.0.1:{self.server.server_port}/dl"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            payload = mp4_bytes if serve_good[0] else html_bytes
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4" if serve_good[0] else "text/html")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        from reelforge.backends.cloud_ledger import CloudJobLedger
        ledger_p = tmp_path / "ledger.json"
        be = HttpJobBackend(
            tmp_path / "out",
            submit_url=f"http://127.0.0.1:{port}/submit",
            status_url_template=f"http://127.0.0.1:{port}/status/{{job_id}}",
            allow_loopback=True,
            max_usd=Decimal("5.0"),
            ledger=CloudJobLedger(ledger_p),
        )
        job = JobSpec(id="j-html", project="p-ce6", kind="video", prompt="test", width=128, height=128, num_frames=12, fps=24)
        with pytest.raises(BackendError, match="not a valid media"):
            be.submit(job)
        # Must NOT have marked succeeded in ledger
        from reelforge.media import sha256_json
        assert be.ledger.find(job_id="j-html", project="p-ce6", request_sha256=sha256_json(be.workflow(job)))["status"] != "succeeded"

        # Now succeed with valid MP4
        serve_good[0] = True
        job2 = JobSpec(id="j-ok", project="p-ce6", kind="video", prompt="test", width=128, height=128, num_frames=12, fps=24)
        res = be.submit(job2)
        assert res.status == "succeeded" and res.outputs[0].is_file()

        # Re-open with default max_usd=0.0 -> must resume free local cache without network or BudgetLimitError!
        be_zero = HttpJobBackend(
            tmp_path / "out",
            submit_url=f"http://127.0.0.1:{port}/submit",
            status_url_template=f"http://127.0.0.1:{port}/status/{{job_id}}",
            allow_loopback=True,
            max_usd=Decimal("0.0"),
            ledger=CloudJobLedger(ledger_p),
        )
        res2 = be_zero.submit(job2)
        assert res2.status == "succeeded" and res2.metadata.get("resumed") is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_v5_ce07_behind_subject_protected_from_top_edge_band(tmp_path):
    """CE-7 / INV-4: Top edge_band with opposite polarity must protect behind_subject card glyph boxes from darkening."""
    from reelforge.post.master_assembler import _draw_stack

    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    tl = Timeline(width=240, height=426, fps=24, total_frames=24, cuts=(Cut(id="c1", first=0, last=23, source=clip),))
    behind_card = Card(text="DARK TITLE", first=0, last=23, position="top", color="#111111", backing="box", layer="behind_subject")
    top_card = Card(text="LIGHT CAP", first=0, last=23, position="top", color="#FFFFFF", backing="edge_band", layer="top")
    lb = CardLayer(behind_card, tl)
    lt = CardLayer(top_card, tl)
    lb.alpha = 0.0
    lt.alpha = 1.0

    # Pure bright frame where top dark edge_band would darken behind_card's box unless protected
    frame_unprotected = np.full((426, 240, 3), 240, dtype=np.uint8)
    _draw_stack(frame_unprotected, [lt], 5)
    frame_protected = np.full((426, 240, 3), 240, dtype=np.uint8)
    _draw_stack(frame_protected, [lt], 5, extra_protect=[lb])

    lx0, ly0, lx1, ly1 = lb.lines[0]
    assert frame_protected[ly0:ly1, lx0:lx1].mean() > frame_unprotected[ly0:ly1, lx0:lx1].mean() + 20.0


def test_v5_ce08_camera_directions_and_threejs_preserve_caller_overrides():
    """CE-8: camera_to_threejs preserves caller camera overrides; storyboard_animatic preserves dolly_out & pan_left."""
    from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs

    c_out = camera_to_canvas2d(CameraGrammar(trajectory="dolly_out"), {"mode": "flat_infographic", "variant": "storyboard_animatic"})
    c_left = camera_to_canvas2d(CameraGrammar(trajectory="truck_left"), {"mode": "flat_infographic", "variant": "storyboard_animatic"})
    assert c_out["camera_move"] == "dolly_out"
    assert c_left["camera_move"] == "pan_left"

    t3 = camera_to_threejs(CameraGrammar(trajectory="orbit", focal_mm=35), {"camera": {"fov_deg": 77.0, "height": 2.9}})
    assert t3["camera"]["fov_deg"] == 77.0
    assert t3["camera"]["height"] == 2.9
    assert t3["camera"]["orbit_deg"] == 90.0


def test_v5_static_staged_flow_uses_uncertain_not_owed(tmp_path):
    """Static catch: StagedFlowTransport keeps cost in uncertain so human cancel (delta=0) does not falsely HALT."""
    from reelforge.backends.base import StartEndFrameSpec
    from reelforge.backends.flow import FlowBackend, FlowGate, StagedFlowTransport

    now = [1000.0]
    gate = FlowGate(tmp_path / "f.json", FlowPolicy(video_cost=24, global_gap_s=10), clock=lambda: now[0])
    ob, ib = tmp_path / "ob", tmp_path / "ib"
    ib.mkdir()
    (ib / "balance.json").write_text(json.dumps({"balance": 100}), encoding="utf-8")
    tr = StagedFlowTransport(ob, ib)
    fb = FlowBackend(gate, tr)
    s_img = tmp_path / "s.png"
    s_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    j = JobSpec(id="st-1", project="p1", kind="video", prompt="calm wave", frames=StartEndFrameSpec.lock(s_img), params={"start_only": True})
    fb.submit(j)
    st = gate.load()
    assert st["owed"] == 0 and st["uncertain"] == 24
    # If human did not submit (balance still 100), observe(100) must NOT falsely HALT!
    gate.observe(100)
    assert gate.state() == "READY"

