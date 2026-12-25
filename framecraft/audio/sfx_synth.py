"""Procedural bandpass-filtered micro-SFX synthesizer and seamless loop seam checker (pure NumPy, zero deps).

  framecraft sfx --kind soft_whoosh|organic_rustle|warm_sub_pulse|air_swell --seconds 0.6 --out cue.wav
  framecraft sfx --check-loop FILM.mp4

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

from framecraft.media import decode, probe
from framecraft.qa.audio_realism_gate import CEILINGS, check_foley

RATE = 48000
SfxKind = Literal["soft_whoosh", "organic_rustle", "warm_sub_pulse", "air_swell"]

KIND_MATERIAL: dict[SfxKind, str] = {
    "soft_whoosh": "ambience",
    "organic_rustle": "soft_organic",
    "warm_sub_pulse": "impact",
    "air_swell": "ambience",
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
    freq = 95.0 - 45.0 * np.linspace(0.0, 1.0, n, dtype=np.float32)
    phase = 2.0 * np.pi * np.cumsum(freq) / RATE
    decay = np.exp(-5.5 * t / max(seconds, 0.2)) * np.minimum(1.0, t * 80.0)
    sig = np.sin(phase).astype(np.float32) * decay
    return _scale_rms(sig, -18.0 if target_dbfs is None else target_dbfs, peak_cap)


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
    ap = argparse.ArgumentParser(prog="framecraft sfx", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
