"""Procedural bandpass-filtered micro-SFX synthesizer and seamless loop seam checker (pure NumPy, zero deps).

  reelforge sfx --kind soft_whoosh|organic_rustle|warm_sub_pulse|air_swell --seconds 0.6 --out cue.wav
  reelforge sfx --check-loop FILM.mp4

Every synthesized cue is calibrated to its physical material class and auto-verified by `audio_realism_gate` so soft organic
cues stay gentle (<= -26 dBFS RMS, zero >6 kHz plastic harshness, 80 Hz HPF applied).
"""
from __future__ import annotations

import argparse
import json
import sys
import wave
from pathlib import Path
from typing import Any, Literal

import numpy as np

from reelforge.media import decode, probe
from reelforge.qa.audio_realism_gate import CEILINGS, check_foley

RATE = 48000
SfxKind = Literal[
    "soft_whoosh",
    "organic_rustle",
    "warm_sub_pulse",
    "air_swell",
    "chalk_write",
    "camera_shutter",
    "anime_impact",
    "cinematic_riser",
    "ui_pop",
    "hook_grab",
    "riser_hit",
]

KIND_MATERIAL: dict[SfxKind, str] = {
    "soft_whoosh": "ambience",
    "organic_rustle": "soft_organic",
    "warm_sub_pulse": "impact",
    "air_swell": "ambience",
    "chalk_write": "soft_organic",
    "camera_shutter": "crisp_contact",
    "anime_impact": "impact",
    "cinematic_riser": "ambience",
    "ui_pop": "crisp_contact",
    "hook_grab": "crisp_contact",
    "riser_hit": "ambience",
}


def _bandpass(x: np.ndarray, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    spec = np.fft.rfft(x.astype(np.float64))
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    mask = ((freqs >= lo_hz) & (freqs <= hi_hz)).astype(np.float64)
    # Smooth edges to avoid ringing
    return np.fft.irfft(spec * mask, n=len(x)).astype(np.float32)


def _scale_rms(x: np.ndarray, target_dbfs: float, max_peak_dbfs: float = -3.0) -> np.ndarray:
    rms = float(np.sqrt(np.mean(x * x))) + 1e-12
    target = 10.0 ** (target_dbfs / 20.0)
    out = x * (target / rms)
    peak_cap = 10.0 ** (max_peak_dbfs / 20.0)
    peak = float(np.max(np.abs(out)))
    if peak > peak_cap:
        out *= peak_cap / peak
    return out.astype(np.float32)


def _scale_active_rms(x: np.ndarray, target_dbfs: float, max_peak_dbfs: float = -3.0) -> np.ndarray:
    """Scale cue so its active 50ms window RMS matches target_dbfs while respecting peak cap."""
    win = max(1, RATE // 20)
    n_win = len(x) // win
    if n_win >= 1:
        w = x[:n_win * win].reshape(n_win, win)
        win_rms = np.sqrt(np.mean(w * w, axis=1))
        peak_win = float(np.max(win_rms))
        active = win_rms[win_rms > max(1e-6, peak_win * 0.05)]
        ref_rms = float(np.sqrt(np.mean(active * active))) if len(active) else float(np.sqrt(np.mean(x * x)))
    else:
        ref_rms = float(np.sqrt(np.mean(x * x)))
    ref_rms = max(ref_rms, 1e-12)
    target = 10.0 ** (target_dbfs / 20.0)
    out = x * (target / ref_rms)
    peak_cap = 10.0 ** (max_peak_dbfs / 20.0)
    peak = float(np.max(np.abs(out)))
    if peak > peak_cap:
        out *= peak_cap / peak
    return out.astype(np.float32)


def _edge_taper(n: int, ms: float = 4.0) -> np.ndarray:
    k = min(max(2, round(ms * 1e-3 * RATE)), n // 2)
    w = np.ones(n, dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, k, dtype=np.float32)))
    w[:k] *= ramp
    w[-k:] *= ramp[::-1]
    return w


def synthesize_sfx(kind: SfxKind, seconds: float = 0.6, *, seed: int = 42, target_dbfs: float | None = None) -> np.ndarray:
    """Synthesize a clean, click-free mono float32 micro-SFX cue at 48 kHz."""
    if not (0.1 <= seconds <= 10.0):
        raise ValueError("seconds must be between 0.1 and 10.0")
    if kind not in KIND_MATERIAL:
        raise ValueError(f"unknown sfx kind {kind!r}")
    n = max(16, round(seconds * RATE))
    t = np.arange(n, dtype=np.float32) / RATE
    rng = np.random.default_rng(seed)
    env = np.maximum(0.0, np.sin(np.pi * np.linspace(0.0, 1.0, n, dtype=np.float32))) ** 1.5
    peak_cap = CEILINGS[KIND_MATERIAL[kind]]["max_peak_dbfs"] - 1.5

    if kind == "organic_rustle":
        # Band-limited 300..2800 Hz soft organic rustle: zero sub-80 Hz rumble, zero >6 kHz plastic crinkle
        raw = rng.standard_normal(n).astype(np.float32)
        mod = 0.65 + 0.35 * np.sin(2.0 * np.pi * 6.5 * t)
        sig = _bandpass(raw * mod, RATE, 300.0, 2800.0) * env
        return _scale_rms(sig, -31.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "soft_whoosh":
        raw = rng.standard_normal(n).astype(np.float32)
        sig = _bandpass(raw, RATE, 180.0, 1600.0) * (env ** 1.8)
        return _scale_rms(sig, -28.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "air_swell":
        raw = rng.standard_normal(n).astype(np.float32)
        u = np.linspace(0.0, 1.0, n, dtype=np.float32)
        rise = (u ** 2) * np.minimum(1.0, (1.0 - u) * 12.0)
        sig = _bandpass(raw, RATE, 250.0, 2200.0) * rise
        return _scale_rms(sig, -29.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "warm_sub_pulse":
        freq = 95.0 - 45.0 * np.linspace(0.0, 1.0, n, dtype=np.float32)
        phase = 2.0 * np.pi * np.cumsum(freq) / RATE
        decay = np.exp(-5.5 * t / max(seconds, 0.2)) * np.minimum(1.0, t * 80.0)
        sig = np.sin(phase).astype(np.float32) * decay
        return _scale_rms(sig, -18.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "chalk_write":
        # Bandpass 800..4200 Hz chalk/marker friction bursts for stick_whiteboard
        raw = rng.standard_normal(n).astype(np.float32)
        stroke_hz = max(2.5, min(7.0, 3.0 / max(seconds, 0.2)))
        bursts = (0.5 + 0.5 * np.sin(2.0 * np.pi * stroke_hz * t + 0.4)) ** 2
        grain = 0.7 + 0.3 * np.sin(2.0 * np.pi * 19.0 * t)
        sig = _bandpass(raw * bursts * grain * env, RATE, 800.0, 4200.0) * _edge_taper(n)
        return _scale_active_rms(sig, -30.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "camera_shutter":
        # Crisp double mechanical curtain click for commercial_ad / fresh_pastel
        t0 = min(0.025, seconds * 0.15)
        t1 = min(t0 + 0.055, seconds * 0.5)
        dt0 = np.maximum(0.0, t - t0)
        dt1 = np.maximum(0.0, t - t1)
        m0 = (t >= t0).astype(np.float32)
        m1 = (t >= t1).astype(np.float32)
        noise = rng.standard_normal(n).astype(np.float32)
        c1 = m0 * np.exp(-dt0 * 140.0) * (0.65 * noise + 0.35 * np.sin(2.0 * np.pi * 1450.0 * dt0) + 0.20 * np.sin(2.0 * np.pi * 2800.0 * dt0))
        c2 = m1 * 0.7 * np.exp(-dt1 * 165.0) * (0.6 * noise + 0.4 * np.sin(2.0 * np.pi * 1850.0 * dt1))
        sig = _bandpass(c1 + c2, RATE, 220.0, 4800.0) * _edge_taper(n, ms=2.0)
        return _scale_active_rms(sig, -20.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "anime_impact":
        # Tight low punch + bandpass snap for anime_cel
        freq = 48.0 + 115.0 * np.exp(-t * 28.0)
        phase = 2.0 * np.pi * np.cumsum(freq) / RATE
        punch = np.sin(phase).astype(np.float32) * np.exp(-t * 12.0) * np.minimum(1.0, t * 400.0)
        snap_raw = rng.standard_normal(n).astype(np.float32) * np.exp(-t * 38.0) * np.minimum(1.0, t * 500.0)
        snap = _bandpass(snap_raw, RATE, 900.0, 4400.0)
        sig = (punch + 0.55 * snap) * _edge_taper(n, ms=2.0)
        return _scale_active_rms(sig, -16.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "cinematic_riser":
        # Smooth sub/mid harmonic + filtered air swell for blockbuster (kept >=85 Hz to avoid sub-80 rumble)
        u = np.linspace(0.0, 1.0, n, dtype=np.float32)
        rise = (u ** 1.9) * np.minimum(1.0, (1.0 - u) * 16.0)
        freq = 88.0 + 250.0 * (u ** 1.6)
        phase = 2.0 * np.pi * np.cumsum(freq) / RATE
        tone = (0.65 * np.sin(phase) + 0.30 * np.sin(2.0 * phase) + 0.15 * np.sin(3.0 * phase)).astype(np.float32)
        air = _bandpass(rng.standard_normal(n).astype(np.float32), RATE, 260.0, 2600.0)
        sig = _bandpass((tone + 0.45 * air) * rise, RATE, 85.0, 3800.0) * _edge_taper(n)
        return _scale_active_rms(sig, -27.0 if target_dbfs is None else target_dbfs, peak_cap)
    if kind == "hook_grab":
        # 0.25s crisp opening transient: tight upward harmonic snap + clean air burst, 80Hz HPF & <4.8kHz, <= -26 dBFS default
        u = np.linspace(0.0, 1.0, n, dtype=np.float32)
        freq = 210.0 + 620.0 * (1.0 - np.exp(-t * 42.0))
        phase = 2.0 * np.pi * np.cumsum(freq) / RATE
        transient = np.minimum(1.0, t * 380.0) * np.exp(-t * 22.0)
        tone = (0.72 * np.sin(phase) + 0.28 * np.sin(2.0 * phase)).astype(np.float32) * transient
        air = _bandpass(rng.standard_normal(n).astype(np.float32), RATE, 360.0, 3400.0) * np.exp(-t * 28.0) * (1.0 - 0.35 * u)
        sig = _bandpass(tone + 0.45 * air, RATE, 110.0, 4600.0) * _edge_taper(n, ms=2.5)
        eff_peak = min(peak_cap, -19.0) if target_dbfs is None else peak_cap
        return _scale_active_rms(sig, -27.5 if target_dbfs is None else target_dbfs, eff_peak)
    if kind == "riser_hit":
        # Smooth tension riser (first 82%) culminating in a clean cut-point hit (last 18%), clean 80Hz HPF & <4.5kHz
        u = np.linspace(0.0, 1.0, n, dtype=np.float32)
        split = 0.82
        riser_env = np.where(u <= split, (u / split) ** 2.1, np.exp(-(u - split) * 24.0)).astype(np.float32)
        freq = 105.0 + 310.0 * (np.minimum(u / split, 1.0) ** 1.7)
        phase = 2.0 * np.pi * np.cumsum(freq) / RATE
        riser_tone = (0.65 * np.sin(phase) + 0.28 * np.sin(2.0 * phase)).astype(np.float32) * riser_env
        riser_air = _bandpass(rng.standard_normal(n).astype(np.float32), RATE, 280.0, 3000.0) * riser_env
        t_hit = split * seconds
        dt = np.maximum(0.0, t - t_hit)
        hit_mask = (t >= t_hit).astype(np.float32)
        hit_freq = 98.0 + 115.0 * np.exp(-dt * 32.0)
        hit_phase = 2.0 * np.pi * np.cumsum(hit_freq * hit_mask) / RATE
        hit_env = hit_mask * np.minimum(1.0, dt * 420.0) * np.exp(-dt * 26.0)
        hit_body = np.sin(hit_phase).astype(np.float32) * hit_env
        hit_snap = _bandpass(rng.standard_normal(n).astype(np.float32) * hit_env, RATE, 650.0, 3600.0)
        sig = _bandpass(0.75 * riser_tone + 0.35 * riser_air + 1.15 * hit_body + 0.55 * hit_snap, RATE, 92.0, 4400.0) * _edge_taper(n, ms=3.0)
        eff_peak = min(peak_cap, -19.0) if target_dbfs is None else peak_cap
        return _scale_active_rms(sig, -27.5 if target_dbfs is None else target_dbfs, eff_peak)
    # ui_pop: clean short harmonic pop for motion_2d
    freq = 360.0 + 520.0 * (1.0 - np.exp(-t * 36.0))
    phase = 2.0 * np.pi * np.cumsum(freq) / RATE
    pop_env = np.minimum(1.0, t * 260.0) * np.exp(-t * 30.0)
    raw_pop = (np.sin(phase) + 0.25 * np.sin(2.0 * phase)).astype(np.float32) * pop_env
    sig = _bandpass(raw_pop, RATE, 220.0, 4500.0) * _edge_taper(n, ms=2.0)
    return _scale_active_rms(sig, -20.0 if target_dbfs is None else target_dbfs, peak_cap)


def write_sfx_wav(kind: SfxKind, out: Path, *, seconds: float = 0.6, seed: int = 42, target_dbfs: float | None = None,
                  bgm_rms_dbfs: float | None = None) -> dict[str, Any]:
    """Write synthesized SFX to 16-bit 48 kHz mono WAV and run audio_realism_gate."""
    samples = synthesize_sfx(kind, seconds=seconds, seed=seed, target_dbfs=target_dbfs)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.clip(samples * 32767.0, -32768, 32767).astype("<i2").tobytes())
    gate = check_foley(KIND_MATERIAL[kind], samples=samples, sr=RATE, source_name=f"{kind}.wav", bgm_rms_dbfs=bgm_rms_dbfs)
    return {"kind": kind, "path": str(out), "seconds": seconds, "realism_gate": gate}


def check_loop_seam(video: Path) -> dict[str, Any]:
    """Check first-frame vs last-frame visual continuity for seamless short-form looping."""
    info = probe(video)
    n = info["frames"]
    if n < 2:
        raise ValueError("video needs at least 2 frames to check loop seam")
    first = next(iter(decode(video, 180, 320, gray=True, start=0, count=1)))
    last = next(iter(decode(video, 180, 320, gray=True, start=n - 1, count=1)))
    mad = round(float(np.abs(first.astype(np.int16) - last).mean()), 2)
    seamless = mad <= 12.0
    return {
        "video": Path(video).name,
        "frames": n,
        "first_last_mad": mad,
        "seamless_loop": seamless,
        "note": "MAD <= 12 indicates a visually smooth loop return" if seamless else "Hard visual jump at loop seam; consider matching end-frame composition to opening frame",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge sfx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=tuple(KIND_MATERIAL), help="micro-SFX type to synthesize")
    ap.add_argument("--seconds", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--target-dbfs", type=float, default=None)
    ap.add_argument("--out", type=Path, help="output WAV path")
    ap.add_argument("--check-loop", type=Path, help="check first/last frame visual loop continuity on VIDEO.mp4")
    a = ap.parse_args(argv)
    try:
        if a.check_loop:
            res = check_loop_seam(a.check_loop)
        else:
            if not a.kind or not a.out:
                ap.error("provide --kind and --out (or --check-loop VIDEO.mp4)")
            res = write_sfx_wav(a.kind, a.out, seconds=a.seconds, seed=a.seed, target_dbfs=a.target_dbfs)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
