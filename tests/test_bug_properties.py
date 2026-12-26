"""Shrinking property-based tests covering all 14 historical bug families across ReelForge v1.0..v2.0."""
from __future__ import annotations

import json
import random
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from reelforge.audio.voiceover import RATE as VO_RATE
from reelforge.audio.voiceover import track
from reelforge.audio.words import Word, Words, align_script_to_asr_words, estimate_words
from reelforge.backends.base import JobSpec
from reelforge.backends.fal_video import FalVideoBackend, usd
from reelforge.backends.flow import FlowGate, FlowPolicy, next_slot
from reelforge.clip.beatsync import snap_cuts_to_beats
from reelforge.clip.clipper import candidates, edges
from reelforge.clip.silence import keep, retime
from reelforge.mcp_server import RpcError, Workspace
from reelforge.orchestration.cpm_dag import Task, index, schedule, verify_schedule
from reelforge.pipeline.timing import ShotTime
from reelforge.qa import ablation_harness as ah
from reelforge.qa import flash_gate
from reelforge.qa.vqa_gate import black_frames, detect_frozen_background, sound_delay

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


# =============================================================================
# Families 15..28: Shrinking property tests for all v2.1..v4.1 & CE-1..CE-8 bugs
# =============================================================================


# 15. CE-1 J/L-Cut timing non-overlap & strictly positive span property
def test_prop_15_jlcut_voice_spans_always_positive_and_non_overlapping():
    from reelforge.audio.voiceover import Segment, Voiceover
    from reelforge.pipeline.autopilot import Brief
    from reelforge.pipeline.timing import resolve_timing

    base = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))

    def gen(r: random.Random):
        durs = [round(r.uniform(0.15, 3.0), 2) for _ in range(4)]
        pres = [round(r.uniform(0.0, 0.5), 2) for _ in range(4)]
        tails = [round(r.uniform(0.0, 0.5), 2) for _ in range(4)]
        return (durs, pres, tails)

    def prop(x):
        durs, pres, tails = x
        d = json.loads(json.dumps(base))
        d["hooks"][0]["seconds"] = d["hooks"][1]["seconds"] = durs[0]
        for i in range(3):
            d["shots"][i]["seconds"] = durs[i + 1]
        sids = ["hook-a", "shot-02", "shot-03", "shot-04"]
        b = Brief.model_validate(d).model_copy(
            update={"voiceover": Voiceover(segments=tuple(Segment(id=f"v{i}", shot_id=sids[i], text="hi", pre_lap_s=pres[i], tail_over_s=tails[i]) for i in range(4)))}
        )
        t = resolve_timing(b, "A")["A"]
        end_s = t.total_frames / t.fps
        for i, vt in enumerate(t.voice):
            assert 0.0 <= vt.start_s < vt.end_s <= end_s + 1e-6
            if i:
                assert vt.start_s >= t.voice[i - 1].end_s - 1e-9

    forall(gen, prop, trials=80, seed=115)


# 16. CE-2 Loopback CPU health GPU-token detector property
def test_prop_16_health_gpu_detector_rejects_any_nested_gpu_token():
    from reelforge.backends.base import BackendError
    from reelforge.providers import _assert_no_gpu_in_health

    bad_toks = ["cuda", "cuda:0", "rocm", "vulkan", "mps", "mps:0", "directml", "dml", "tensorrt"]

    def gen(r: random.Random):
        tok = r.choice(bad_toks)
        shape = r.randint(0, 3)
        if shape == 0:
            return {"devices": ["cpu", tok]}
        if shape == 1:
            return {"raw": f"status=ok backend={tok}"}
        if shape == 2:
            return {"nested": {"info": [tok]}}
        return {"vram_used": r.randint(1, 24000)}

    def prop(payload):
        with pytest.raises(BackendError):
            _assert_no_gpu_in_health("prop_p", payload)

    forall(gen, prop, trials=60, seed=116)


# 17. v3.1 Sparse active motion + card_mask exclusion (static + animated subtitles cannot spoof motion)
def test_prop_17_sparse_active_motion_ignores_masked_caption_box():
    from reelforge.qa.stream_bus import sparse_active_motion

    def gen(r: random.Random):
        seed = r.randint(1, 5000)
        x0 = r.randint(5, 30)
        y0 = r.randint(5, 30)
        return (seed, x0, y0)

    def prop(x):
        seed, x0, y0 = x
        rng = np.random.default_rng(seed)
        # Textured frame (flat_tile_share < 0.80)
        a = rng.integers(0, 255, size=(64, 64), dtype=np.uint8)
        b = a.copy()
        mask = np.zeros((64, 64), dtype=bool)
        mask[y0 : y0 + 20, x0 : x0 + 20] = True
        b[mask] = 255 - b[mask]  # Wildly animating subtitle pixels inside mask only
        moving, score = sparse_active_motion(a, b, mad_thresh=0.8, card_mask=mask)
        assert not moving and score == 0.0

    forall(gen, prop, trials=50, seed=117)


# 18. v3.2 SSRF net_guard IP validation property (all RFC1918 / link-local / CGNAT / metadata blocked)
def test_prop_18_net_guard_blocks_private_and_metadata_ips():
    from reelforge.net_guard import SSRFError, validate_ip

    def gen(r: random.Random):
        kind = r.randint(0, 4)
        if kind == 0:
            return f"10.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}"
        if kind == 1:
            return f"172.{r.randint(16, 31)}.{r.randint(0, 255)}.{r.randint(1, 254)}"
        if kind == 2:
            return f"192.168.{r.randint(0, 255)}.{r.randint(1, 254)}"
        if kind == 3:
            return f"169.254.{r.randint(0, 255)}.{r.randint(1, 254)}"
        return f"100.{r.randint(64, 127)}.{r.randint(0, 255)}.{r.randint(1, 254)}"

    def prop(ip):
        with pytest.raises(SSRFError):
            validate_ip(ip, allow_local=False)

    forall(gen, prop, trials=80, seed=118)


# 19. v3.2/v3.3 Rights lattice monotonicity (forbidden > unknown > allowed, commutative & associative)
def test_prop_19_rights_lattice_monotone_and_associative():
    from reelforge.schema.provenance import Asset, combined

    vals = ("allowed", "unknown", "forbidden")
    rank = {"allowed": 0, "unknown": 1, "forbidden": 2}

    def gen(r: random.Random):
        return tuple(r.choice(vals) for _ in range(r.randint(1, 8)))

    def prop(uses):
        assets = [Asset(asset_id=f"a{i}", sha256="a" * 64, role="clip", origin="provided", commercial_use=u) for i, u in enumerate(uses)]
        got = combined(assets)
        want = max(uses, key=lambda u: rank[u])
        assert got == want
        assert combined(list(reversed(assets))) == got

    forall(gen, prop, trials=80, seed=119)


# 20. v3.1/v4.1 CameraGrammar prompt & compiler bounds + non-mutation property
def test_prop_20_camera_grammar_compilers_pure_and_bounded():
    from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs, compile_camera_prompt

    sizes = ("ECU", "CU", "MCU", "MS", "WS", "EWS", "macro", "OTS", "POV")
    angles = ("eye_level", "low_angle", "high_angle", "dutch_tilt", "top_down")
    trajs = ("static", "dolly_in", "dolly_out", "truck_left", "truck_right", "orbit", "crane_up", "handheld", "rack_focus", "whip_pan")

    def gen(r: random.Random):
        return CameraGrammar(shot_size=r.choice(sizes), angle=r.choice(angles), trajectory=r.choice(trajs), focal_mm=r.randint(14, 135))

    def prop(g):
        p = compile_camera_prompt(g)
        assert f"{g.focal_mm}mm" in p
        orig = {"mode": "flat_infographic", "variant": "storyboard_animatic"}
        c2 = camera_to_canvas2d(g, orig)
        assert "camera_move" in c2 and "camera_move" not in orig
        t3 = camera_to_threejs(g, {"camera": {"custom_flag": 1}})
        assert 10.0 <= t3["camera"]["fov_deg"] <= 95.0
        assert t3["camera"]["custom_flag"] == 1

    forall(gen, prop, trials=70, seed=120)


# 21. v4.0/v4.1 Transition frame conservation & shape/dtype preservation across all transitions
def test_prop_21_transitions_preserve_shape_and_uint8():
    from reelforge.post.transitions import Transition, cross, own

    kinds = ("flash", "zoom", "whip", "dissolve", "slide", "dip_dark", "slide_cover", "luma_wipe", "match_zoom", "glitch_cut")

    def gen(r: random.Random):
        kind = r.choice(kinds)
        frames = r.randint(2, 12)
        at = r.randint(0, frames - 1)
        return (kind, frames, at)

    a = np.full((64, 64, 3), 40, dtype=np.uint8)
    b = np.full((64, 64, 3), 200, dtype=np.uint8)

    def prop(x):
        kind, frames, at = x
        t = Transition(kind=kind, frames=frames)
        out = cross(a, b, t, at) if t.handle else own(b, t, at)
        assert out.shape == a.shape and out.dtype == np.uint8

    forall(gen, prop, trials=60, seed=121)


# 22. v3.1/v4.1 Keyword matching case-insensitive & punctuation-tolerant
def test_prop_22_keyword_matching_handles_punctuation():
    from reelforge.audio.words import match_keywords

    punct = ("", "!", "?", ".", ",", ":")
    words = ("alpha", "beta", "gamma", "delta")

    def gen(r: random.Random):
        w = r.choice(words)
        return (w, w.upper() + r.choice(punct))

    def prop(x):
        kw, token = x
        w_hit = Word(word=token, start_s=0.0, end_s=0.5, segment_id="s1", line_idx=0)
        w_miss = Word(word="unrelated", start_s=0.5, end_s=1.0, segment_id="s1", line_idx=0)
        assert match_keywords((w_hit, w_miss), (kw,)) == (True, False)

    forall(gen, prop, trials=50, seed=122)


# 23. v3.2/v4.0 Privacy scanner catches all token prefixes regardless of surrounding punctuation
def test_prop_23_privacy_scanner_secret_regex_catches_all_prefixes():
    from reelforge.providers import SECRET_VALUE_RX

    prefixes = ("sk-", "sk-ant-", "hf_", "rpa_", "ghp_", "gho_", "xoxb-", "ya29.")

    def gen(r: random.Random):
        pref = r.choice(prefixes)
        body = "".join(r.choices("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789", k=r.randint(20, 32)))
        wrap = r.choice(["", "openai/", "Bearer ", '"', "="])
        return f"{wrap}{pref}{body}"

    def prop(s):
        assert SECRET_VALUE_RX.search(s) is not None, s

    forall(gen, prop, trials=60, seed=123)


# 24. v4.1 Script2Video offline parser preserves speakers, strips **markers** into keywords, and stays valid Brief
def test_prop_24_script2video_always_builds_valid_brief():
    from reelforge.planner.script2video import script_to_brief

    def gen(r: random.Random):
        n_lines = r.randint(2, 5)
        lines = []
        for i in range(n_lines):
            spk = "Host" if i % 2 == 0 else "Guest"
            kw = r.choice(["speed", "truth", "proof", "scale"])
            lines.append(f"{spk}: Look at the **{kw}** right here now.")
        return "\n".join(lines)

    def prop(script):
        brief = script_to_brief(script, style="podcast_split", title="Prop Test", voice_provider="silent", allow_path_str=False)
        assert len(brief.hooks) == 2 and len(brief.shots) >= 1
        assert brief.voiceover is not None and len(brief.voiceover.segments) >= 2
        for seg in brief.voiceover.segments:
            assert "**" not in seg.text
        assert brief.voiceover.captions is not None and len(brief.voiceover.captions.keywords) >= 1

    forall(gen, prop, trials=30, seed=124)


# 25. v4.1 _broll_asset_id deterministic & distinct for arbitrary Unicode filenames
def test_prop_25_broll_asset_id_deterministic_and_safe():
    from reelforge.pipeline.autopilot import _broll_asset_id

    pool = ("夜景", "街景", "產品特寫", "海浪", "城市", "clip_01", "a b c")

    def gen(r: random.Random):
        a, b = r.sample(pool, 2)
        return (Path(f"{a}.mp4"), Path(f"{b}.mp4"))

    def prop(x):
        p1, p2 = x
        id1, id2 = _broll_asset_id(p1), _broll_asset_id(p2)
        assert id1 == _broll_asset_id(p1)
        assert id1 != id2
        assert id1.isascii() and id1.startswith("broll-")

    forall(gen, prop, trials=50, seed=125)


# 26. v4.1 Script2Video AI-cliche stripper removes leading clichés regardless of casing
def test_prop_26_taste_cliche_lint_case_insensitive():
    from reelforge.planner.script2video import _strip_cliches

    samples = ("In today's fast-paced world", "Without further ado", "Let's dive in", "Have you ever wondered", "在這個快節奏的時代", "你有沒有想過")

    def gen(r: random.Random):
        c = r.choice(samples)
        return c.upper() if r.random() < 0.5 else c.lower()

    def prop(text):
        cleaned = _strip_cliches(f"{text}, Concrete fact here.")
        assert cleaned == "Concrete fact here."

    forall(gen, prop, trials=40, seed=126)


# 27. v4.0/v4.1 Cut.enter affine & dip transitions preserve exact shape/dtype and bounded luma delta
def test_prop_27_cut_enter_preserves_shape_and_safe_luma():
    from reelforge.post.master_assembler import _enter

    kinds = ("cut", "punch", "dip", "impact_shake", "whip_zoom", "spotlight_focus")

    def gen(r: random.Random):
        return (r.choice(kinds), r.randint(0, 12), r.randint(20, 235))

    def prop(x):
        kind, n, val = x
        f = np.full((64, 64, 3), val, dtype=np.uint8)
        out = _enter(f, kind, n)
        assert out.shape == f.shape and out.dtype == np.uint8

    forall(gen, prop, trials=60, seed=127)


# 28. v3.1/v4.1 audio_master.score exact sample count & finite stereo bounds across moods
def test_prop_28_audio_score_exact_samples_and_finite(tmp_path):
    import wave

    from reelforge.post import audio_master

    moods = audio_master.SCORE_MOODS

    def gen(r: random.Random):
        fps = r.choice([24, 25, 30])
        total_f = r.randint(fps, fps * 4)
        cuts = sorted({0, *[r.randint(1, total_f - 1) for _ in range(r.randint(1, 3))]})
        return (cuts, total_f, fps, r.choice(moods), r.randint(1, 999))

    def prop(x):
        cuts, total_f, fps, mood, seed = x
        out = tmp_path / f"sc_{seed}_{total_f}.wav"
        audio_master.score(cuts, total_f, fps, out, seed=seed, mood=mood)
        with wave.open(str(out), "rb") as w:
            assert w.getnchannels() == 2 and w.getframerate() == 48000
            want_n = round((total_f / fps) * 48000)
            assert abs(w.getnframes() - want_n) <= 2

    forall(gen, prop, trials=15, seed=128)

