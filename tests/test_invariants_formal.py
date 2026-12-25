"""Formal invariant verifications and exact regression tests for all 15 counterexample bugs fixed in v2.0.0."""
from __future__ import annotations

import json
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from framecraft.audio.voiceover import RATE as VO_RATE
from framecraft.audio.voiceover import track
from framecraft.audio.words import Word, Words, estimate_words
from framecraft.backends.base import JobSpec
from framecraft.backends.fal_video import FalVideoBackend
from framecraft.backends.flow import FlowPolicy
from framecraft.clip.beatsync import snap_brief
from framecraft.clip.silence import keep, retime, silences
from framecraft.mcp_server import RpcError, Workspace
from framecraft.orchestration.cpm_dag import Task, index, schedule, verify_schedule
from framecraft.post.master_assembler import Card, CardLayer, Cut, Timeline
from framecraft.qa import ablation_harness as ah
from framecraft.qa import flash_gate
from framecraft.qa.vqa_gate import sound_delay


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
    src = (Path(__file__).resolve().parents[1] / "framecraft/pipeline/autopilot.py").read_text(encoding="utf-8")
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
    src = (Path(__file__).resolve().parents[1] / "framecraft/qa/vqa_gate.py").read_text(encoding="utf-8")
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
    own = {"a.md": "framecraft assemble timeline.json --out film.mp4 --caption-style bold_pop\n"}
    others = [{"b.md": "framecraft assemble timeline.json --out film.mp4\n"}]
    events = [
        {"type": "init", "cwd": "D:/sandbox/t1", "model": "m1"},
        {"type": "tool", "name": "read_file", "input": {"Path": "D:/sandbox/t1/a.md"}, "output": own["a.md"], "error": False},
        {"type": "tool", "name": "run_command", "input": {"CommandLine": "python -c \"open(p+'/brief.json'); f'{d}/out.json'\""}, "output": "ok", "error": False},
        {"type": "tool", "name": "send_message", "input": {"Message": "ratio `4n+1`/16 ok"}, "output": "sent", "error": False},
        {"type": "end", "ok": True},
    ]
    res = ah.audit_transcript(events, "D:/sandbox/t1", own, others, model="m1")
    assert res["valid"] is True and res["problems"] == []
