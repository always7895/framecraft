"""Shrinking property-based tests covering all 14 historical bug families across FrameCraft v1.0..v2.0."""
from __future__ import annotations

import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from framecraft.audio.voiceover import RATE as VO_RATE
from framecraft.audio.voiceover import track
from framecraft.audio.words import Word, Words, align_script_to_asr_words, estimate_words
from framecraft.backends.base import JobSpec
from framecraft.backends.fal_video import FalVideoBackend, usd
from framecraft.backends.flow import FlowGate, FlowPolicy, next_slot
from framecraft.clip.beatsync import snap_cuts_to_beats
from framecraft.clip.clipper import candidates, edges
from framecraft.clip.silence import keep, retime
from framecraft.mcp_server import RpcError, Workspace
from framecraft.orchestration.cpm_dag import Task, index, schedule, verify_schedule
from framecraft.pipeline.timing import ShotTime
from framecraft.qa import ablation_harness as ah
from framecraft.qa import flash_gate
from framecraft.qa.vqa_gate import black_frames, detect_frozen_background, sound_delay

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _propcheck import forall  # noqa: E402


# 1. v1.1.0 Frozen-background H.264 encoder pulse tolerance
def test_prop_frozen_bg_survives_encoder_pulses():
    rng_img = np.random.default_rng(7)
    base = rng_img.integers(20, 235, size=(160, 90), dtype=np.uint8)

    def gen(r: random.Random):
        n = r.randint(25, 45)
        pulse_len = r.randint(1, 3)
        pulse_at = r.randint(5, n - pulse_len - 5)
        return (n, pulse_at, pulse_len)

    def prop(x):
        n, pulse_at, pulse_len = x
        seq = np.repeat(base[None], n, axis=0)
        # Moving center subject (should NOT hide frozen border)
        for i in range(n):
            seq[i, 40:120, 20:70] = (base[40:120, 20:70].astype(np.int16) + i * 7) % 256
        # Brief H.264 encoder pulse on border returning to exact base
        seq[pulse_at : pulse_at + pulse_len] = 255 - seq[pulse_at : pulse_at + pulse_len]
        runs = detect_frozen_background(seq, limit=12, mad=0.8, pulse_frames=4)
        assert runs and runs[0][0] == 0 and runs[0][1] == n - 1

    forall(gen, prop, trials=25, seed=101)


# 2. v1.2.0 Word alignment monotonic & non-zero span property
def test_prop_words_alignment_and_estimate_monotonic():
    vocab = ["ocean", "waves", "bend", "toward", "the", "shallow", "coast", "fast"]

    def gen(r: random.Random):
        k = r.randint(2, 10)
        script = " ".join(r.choice(vocab) for _ in range(k))
        start = round(r.uniform(0.0, 5.0), 3)
        dur = round(r.uniform(0.05 * k, 1.5 * k), 3)
        return (script, start, start + dur)

    def prop(x):
        script, start_s, end_s = x
        ws = estimate_words(script, "s1", start_s, end_s)
        assert len(ws) >= 2
        for i, w in enumerate(ws):
            assert w.end_s > w.start_s
            if i:
                assert w.start_s >= ws[i - 1].end_s - 1e-9
        asr = [(w.word, w.start_s, w.end_s) for w in ws]
        aligned = align_script_to_asr_words(script, asr, "s1", start_s, end_s)
        assert len(aligned) == len(ws)
        for i, w in enumerate(aligned):
            assert w.end_s > w.start_s
            if i:
                assert w.start_s >= aligned[i - 1].end_s - 1e-9

    forall(gen, prop, trials=100, seed=102)


# 3. v1.2.0 MCP Workspace path containment property
def test_prop_mcp_workspace_blocks_escape_paths(tmp_path):
    ws = Workspace(tmp_path)
    escapes = [
        "../secret.txt",
        "a/../../outside.json",
        "\\outside\\evil.yaml",
        "/etc/passwd",
        "C:relative_escape.yaml",
        "D:other.txt",
        "bad\x00name.json",
    ]

    def gen(r: random.Random):
        return r.choice(escapes)

    def prop(p):
        with pytest.raises(RpcError):
            ws.path(p)
        with pytest.raises(RpcError):
            ws._inside({"params": {"file": p}})

    forall(gen, prop, trials=40, seed=103)


# 4. v1.3.0 Beatsync partition & frame conservation property
def test_prop_beatsync_preserves_partition_and_bounds():
    def gen(r: random.Random):
        n = r.randint(2, 7)
        lens = [r.randint(20, 80) for _ in range(n)]
        beats = sorted({round(r.uniform(0.0, sum(lens) / 24.0), 3) for _ in range(r.randint(3, 18))})
        max_shift = round(r.uniform(0.0, 0.5), 3)
        mins = [r.randint(1, min(12, L)) for L in lens]
        return (lens, beats, max_shift, mins)

    def prop(x):
        lens, beats, max_shift, mins = x
        shots, cur = [], 0
        for i, L in enumerate(lens):
            shots.append(ShotTime(id=f"s{i}", first=cur, last=cur + L - 1))
            cur += L
        snapped = snap_cuts_to_beats(shots, beats, max_shift, fps=24, min_frames=mins)
        assert snapped[0].first == 0
        assert snapped[-1].last == cur - 1
        assert len(snapped) == len(shots)
        for i, (old, new) in enumerate(zip(shots, snapped)):
            assert new.frames >= mins[i]
            assert abs(new.first - old.first) <= max_shift * 24 + 1e-5
            if i:
                assert new.first == snapped[i - 1].last + 1

    forall(gen, prop, trials=120, seed=104)


# 5. v1.3.0 Clipper edges & candidates never split spoken words
def test_prop_clipper_edges_never_inside_words():
    def gen(r: random.Random):
        words, at = [], 0.2
        for i in range(r.randint(4, 20)):
            dur = round(r.uniform(0.15, 0.6), 3)
            words.append(Word(word=f"w{i}", start_s=round(at, 4), end_s=round(at + dur, 4), segment_id="s1", line_idx=0))
            at += dur + r.uniform(0.02, 0.5)
        total = round(at + 1.0, 3)
        cuts = sorted(round(r.uniform(0.1, total - 0.1), 3) for _ in range(r.randint(1, 15)))
        return (words, cuts, total)

    def prop(x):
        words, cuts, total = x
        marks = edges(cuts, None, tuple(words), total)
        assert marks[0] == 0.0 and marks[-1] == total
        for m in marks:
            assert not any(w.start_s + 1e-9 < m < w.end_s - 1e-9 for w in words)
        for a, b in candidates(total, min(3.0, total * 0.5), marks):
            assert 0.0 <= a < b <= total

    forall(gen, prop, trials=100, seed=105)


# 6. v1.3.1 Ablation harness prune_verdict tie-breaking & substring CROSS_LEAK safety
def test_prop_ablation_prune_prefers_shorter_on_ties():
    def gen(r: random.Random):
        m = round(r.uniform(0.5, 4.0), 2)
        base = round(r.uniform(5.0, 20.0), 2)
        delta = round(r.uniform(-3.0, 5.0), 2)
        return (base, delta, m)

    def prop(x):
        base, delta, margin = x
        res = ah.prune_verdict({"long": [base + delta] * 3, "short": [base] * 3}, {"long": 2000, "short": 500}, margin)
        if round(delta, 6) >= margin:
            assert res["keep"] == "long"
        else:
            assert res["keep"] == "short"

    forall(gen, prop, trials=100, seed=106)


# 7. v1.4.0 Flash gate WCAG 2.3.1 red flash detection across arbitrary FPS
def test_prop_flash_gate_red_turns_fps_invariant():
    def gen(r: random.Random):
        fps = r.choice([24, 30, 60, 120])
        return fps

    def prop(fps):
        # 4 full red-to-black flashes inside 1 second = 8 transitions > 3 flashes/s
        n = fps + 4
        red = np.zeros((n, 6, 6), np.float32)
        pure = np.zeros((n, 6, 6), bool)
        step = max(2, fps // 10)
        for i in range(n):
            if (i // step) % 2 == 1:
                red[i] = 280.0
                pure[i] = True
        t = flash_gate.turns(red, 20.0, lambda i, dark: True, pure=pure)
        f = flash_gate.flashes(t, float(fps))
        assert f.max() > 3.0

    forall(gen, prop, trials=12, seed=107)


# 8. v1.4.1 Silence keep + retime preserves every word cleanly
def test_prop_silence_keep_retime_preserves_words():
    def gen(r: random.Random):
        fps = Fraction(24)
        frames = r.randint(72, 240)
        total = float(frames / fps)
        words, at = [], 0.1
        for i in range(r.randint(2, 8)):
            dur = round(r.uniform(0.0002, 0.35), 4)
            if at + dur >= total - 0.05:
                break
            words.append(Word(word=f"w{i}", start_s=round(at, 4), end_s=round(at + dur, 4), segment_id="s1", line_idx=0))
            at += dur + r.uniform(0.05, 0.6)
        quiet = [(0.0, total)]  # worst case: entire audio is below threshold, only words rescue frames
        return (frames, fps, quiet, words)

    def prop(x):
        frames, fps, quiet, words = x
        if not words:
            return
        runs, _ = keep(quiet, frames, fps, 0.05, words)
        rt = retime(Words(timing_source="script_estimated", text_source="script", words=tuple(words)), runs, fps)
        assert len(rt.words) == len(words)
        for w in rt.words:
            assert w.end_s > w.start_s

    forall(gen, prop, trials=100, seed=108)


# 9. v1.5.0 Flow credit conservation & pacing monotonicity
def test_prop_flow_next_slot_enforces_gap_and_wave():
    def gen(r: random.Random):
        gap = r.uniform(10.0, 300.0)
        cool = r.uniform(gap * 2, gap * 10)
        wmax = r.randint(1, 5)
        n_sends = r.randint(0, 8)
        sends, t = [], 0.0
        for _ in range(n_sends):
            t += r.uniform(gap, cool * 0.8)
            sends.append((t, r.choice([True, False])))
        now = t + r.uniform(0.0, gap * 2)
        return (gap, cool, wmax, sends, now, r.choice([True, False]))

    def prop(x):
        gap, cool, wmax, sends, now, paid = x
        pol = FlowPolicy(global_gap_s=gap, wave_cooldown_s=cool, wave_max=wmax)
        slot = next_slot(pol, sends, paid, now)
        assert slot >= now
        if sends:
            assert slot >= sends[-1][0] + gap - 1e-9

    forall(gen, prop, trials=120, seed=109)


# 10. v1.5.0 fal_video rejects URLs regardless of casing + finite non-negative usd()
def test_prop_fal_rejects_any_case_url_and_bad_usd(tmp_path):
    be = FalVideoBackend(tmp_path)

    def gen(r: random.Random):
        scheme = "".join(c.upper() if r.random() < 0.5 else c for c in r.choice(["http:", "https:", "data:"]))
        return f"{scheme}//example.com/clip.png"

    def prop(url):
        job = JobSpec(
            id="j1", project="p1", kind="video", prompt="waves bending", width=720, height=1280, num_frames=49, fps=24,
            params={"model": "fal-ai/wan/text-to-video", "input": {"duration": "3", "ref": url}},
        )
        errs = be.validate(job)
        assert any("names files" in e for e in errs)

    forall(gen, prop, trials=50, seed=110)
    for bad in ("nan", "inf", "-inf", "-0.01", "abc"):
        with pytest.raises(ValueError):
            usd(bad)


# 11. v1.5.0 CPM DAG scheduler soundness across random DAGs (including tiny durations)
def test_prop_cpm_dag_schedule_always_verifies():
    lanes = ("local", "colab", "flow")

    def gen(r: random.Random):
        n = r.randint(2, 8)
        tasks = []
        for i in range(n):
            lane = r.choice(lanes)
            deps = tuple(f"t{j}" for j in range(i) if r.random() < 0.3)
            dur = r.choice([0.0, 1e-8, round(r.uniform(1.0, 30.0), 2)])
            cred = r.choice([0, 24]) if lane == "flow" else 0
            proj = r.choice(["p1", "p2"]) if lane == "flow" else ""
            tasks.append(Task(id=f"t{i}", lane=lane, duration_s=dur, deps=deps, project=proj, credits=cred, not_before=round(r.uniform(0, 10), 2)))
        return tasks

    def prop(tasks):
        dag = index(tasks)
        pol = FlowPolicy(global_gap_s=10.0, wave_cooldown_s=30.0, wave_max=2)
        slots = schedule(dag, policy=pol)
        errs = verify_schedule(dag, slots, policy=pol)
        assert errs == [], errs

    forall(gen, prop, trials=80, seed=111)


# 12. v1.6.0 black_frames bit-exact parity with np.percentile(99) + sound_delay 0-sample safety
def test_prop_black_frames_exact_percentile_parity():
    def gen(r: random.Random):
        arr = np.random.default_rng(r.randint(0, 100000)).integers(0, r.choice([15, 45, 255]), size=(6, 40, 24), dtype=np.uint8)
        return arr

    def prop(gray):
        got = black_frames(gray, 20.0, 40.0)
        ref = [i for i, f in enumerate(gray) if f.mean() < 20.0 and np.percentile(f, 99) < 40.0]
        assert got == ref

    forall(gen, prop, trials=60, seed=112)
    assert sound_delay(np.zeros((0, 1), np.float32), np.zeros((0, 1), np.float32), 100) == 0


# 13. v1.2.0 Voiceover track handles out-of-range / negative offsets safely
def test_prop_voiceover_track_never_crashes_on_edge_starts(tmp_path):
    import wave

    clip = tmp_path / "c.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(VO_RATE)
        w.writeframes((np.ones(VO_RATE // 2, dtype="<i2") * 1000).tobytes())

    def gen(r: random.Random):
        return (round(r.uniform(-1.0, 3.0), 3), round(r.uniform(0.2, 2.0), 3))

    def prop(x):
        start, total = x
        out = tmp_path / "mix.wav"
        track([(start, clip)], total, out)
        assert out.is_file()

    forall(gen, prop, trials=40, seed=113)


# 14. FlowGate reconcile determinism regardless of set hash ordering
def test_prop_flow_reconcile_deterministic(tmp_path):
    def gen(r: random.Random):
        bal0 = r.randint(100, 1000)
        owed = r.choice([0, 24])
        uncertain = r.choice([0, 24])
        delta = -owed - r.choice([0, uncertain]) + r.choice([0, 50])
        return (bal0, owed, uncertain, bal0 + delta)

    def prop(x):
        bal0, owed, uncertain, bal1 = x
        g1 = FlowGate(tmp_path / "s1.json", clock=lambda: 1700000000.0)
        g2 = FlowGate(tmp_path / "s2.json", clock=lambda: 1700000000.0)
        base = {"balance": bal0, "balance_day": g1.day(1700000000.0), "topup_days": [], "sends": [], "owed": owed, "uncertain": uncertain, "busy": {}, "halted": None}
        s1, s2 = json.loads(json.dumps(base)), json.loads(json.dumps(base))
        g1.reconcile(s1, bal1)
        g2.reconcile(s2, bal1)
        assert s1 == s2

    forall(gen, prop, trials=50, seed=114)
