"""Sound master: a synthesized score with a hit on every cut, gain and limiting to a loudness target, measured after AAC encoding."""
from __future__ import annotations

import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from framecraft.media import run, tool
from framecraft.qa.vqa_gate import loudness

RATE = 48000


def score(cuts: Sequence[int], total: int, fps: int, out, seed: int = 0) -> Path:
    """Original placeholder score as a stereo WAV: soft chord, pulse and one hit per cut. cuts: first frame of every shot."""
    n = round(total / fps * RATE)
    t = np.arange(n) / RATE
    rng = np.random.default_rng(seed)
    pad = sum(np.sin(2 * np.pi * f * t + p) * a for f, p, a in ((110, 0, 0.5), (164.81, 1, 0.3), (220, 2, 0.25), (277.18, 3, 0.15)))
    pad *= 0.10 * (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
    wide = 0.02 * np.sin(2 * np.pi * 329.63 * t + np.sin(2 * np.pi * 0.4 * t))
    mix = np.stack([pad + wide, pad - wide])
    for c in cuts:
        at = round(c / fps * RATE)
        s = np.arange(min(RATE, n - at)) / RATE
        hit = 0.55 * np.sin(2 * np.pi * (48 * s + 6 * (1 - np.exp(-s * 18)))) * np.exp(-s * 5)
        click = 0.12 * rng.standard_normal(len(s)) * np.exp(-s * 45)
        bell = 0.12 * np.sin(2 * np.pi * 880 * s) * np.exp(-s * 7)
        mix[:, at:at + len(s)] += (hit + click + bell) * np.minimum(1, s * 1500)
    mix *= np.minimum(1, (n - np.arange(n)) / (0.15 * RATE))
    with wave.open(str(out), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(mix.T, -1, 1) * 32767).astype("<i2").tobytes())
    return Path(out)


def master(source, out, lufs: float = -14.0, max_peak: float = -1.0) -> dict:
    """Bring a mix to the target. The limiter works at 4x rate, so peaks between samples are caught. Measured on an AAC copy, like the film."""
    gain, limit = 0.0, max_peak - 1
    with tempfile.TemporaryDirectory() as t:
        copy = Path(t) / "check.mp4"
        for _ in range(8):
            chain = f"volume={gain:.3f}dB,aresample={4 * RATE},alimiter=limit={10 ** (limit / 20):.5f}:attack=2:release=60:level=disabled,aresample={RATE}"
            run([tool("ffmpeg"), "-v", "error", "-y", "-i", str(source), "-af", chain, "-c:a", "pcm_s24le", "-ac", "2", str(out)])
            # the picture is a dummy: loudness() reads films
            run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=16x16:r=5", "-i", str(out), "-shortest",
                 "-c:v", "libx264", "-c:a", "aac", "-b:a", "192k", str(copy)])
            got = loudness(copy)
            if got["lufs"] < -60:
                raise ValueError("the mix is silent")
            if abs(got["lufs"] - lufs) <= 0.5 and got["true_peak"] <= max_peak - 0.2:
                return {**got, "gain_db": round(gain, 2), "target_lufs": lufs}
            gain += lufs - got["lufs"]
            limit -= max(0.0, got["true_peak"] - (max_peak - 0.4))  # AAC adds peaks of its own
    raise ValueError(f"cannot reach {lufs} LUFS below {max_peak} dBTP: last try {got}; reduce the dynamics of the mix")
