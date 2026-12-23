"""Sound master: a synthesized score with a hit on every cut, music that steps back under a voice, gain and limiting to a loudness target, measured
after AAC encoding."""
from __future__ import annotations

import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from framecraft.audio.voiceover import Ducking
from framecraft.media import AudioDurationMismatchError, Encoder, audio_seconds, run, tool
from framecraft.qa.vqa_gate import loudness

RATE = 48000
VOICE_DB = -20.0  # RMS of the voice while it speaks, before the master gain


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


def _level(x: np.ndarray, rate: int) -> tuple[float, np.ndarray]:
    """(RMS in dBFS while there is sound, which samples those are), judged in blocks of 50 ms. A silent signal gives -inf."""
    size = rate // 20
    power = np.array([np.mean(x[i:i + size] ** 2) for i in range(0, len(x), size)])
    on = power > max(1e-5, power.max(initial=0) * 1e-3)
    return (float(10 * np.log10(power[on].mean())) if on.any() else -np.inf), np.repeat(on, size)[:len(x)]


def duck(bed, voice, out, seconds: float, d: Ducking | None = None, loop: bool = False) -> dict:
    """Voice over music: a compressor on the music that listens to the voice (FFmpeg sidechaincompress). Writes a stereo WAV of exactly `seconds`,
    in floating point, so peaks above 0 dB reach the limiter of master() unharmed.

    bed: music and effects, or None for a voice alone. loop: repeat the bed. ducked_db in the answer is measured on this very mix: how much quieter
    the bed is while somebody speaks."""
    d, rate = d or Ducking(), 16000
    if (got := audio_seconds(voice)) > seconds + Encoder.AUDIO_TOLERANCE_S:
        raise AudioDurationMismatchError(f"the voice lasts {got:.2f} s, the film {seconds:.2f} s; shorten the text or lengthen the film")

    def samples(path, *fmt) -> np.ndarray:
        raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", *fmt, "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]).stdout
        return np.frombuffer(raw, "<f4").astype(np.float64)

    speech = samples(voice)
    level, on = _level(speech, rate)
    gain = min(VOICE_DB - level, -1 - 20 * np.log10(np.abs(speech).max())) if np.isfinite(level) else 0.0
    source = [*(["-stream_loop", "-1"] if loop else []), "-i", str(bed)] if bed else ["-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo"]
    fit, cut = f"apad,atrim=end={seconds + 1:.6f}", f"atrim=end={seconds:.6f}"  # the compressor drops its last buffers, so that has to be padding
    graph = (f"[0:a:0]aresample={RATE},aformat=channel_layouts=stereo,volume={d.bed_db}dB,{fit},asplit[bed][full];[full]{cut}[before];"
             f"[1:a:0]aresample={RATE},aformat=channel_layouts=mono,volume={gain:.3f}dB,pan=stereo|c0=c0|c1=c0,{fit},asplit[key][voice];"
             f"[bed][key]sidechaincompress=threshold={10 ** (d.threshold_db / 20):.6f}:ratio={d.ratio}:attack={d.attack_ms}:release={d.release_ms}[low];"
             f"[low]{cut},asplit[under][after];[voice]{cut}[speech];[under][speech]amix=inputs=2:normalize=0:duration=first[mix]")
    with tempfile.TemporaryDirectory() as t:
        a, b = Path(t) / "before.wav", Path(t) / "after.wav"
        side = ["-c:a", "pcm_f32le", "-ac", "1", "-ar", str(rate)]
        run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", *source, "-i", str(voice), "-filter_complex", graph,
             "-map", "[mix]", "-c:a", "pcm_f32le", str(out), "-map", "[before]", *side, str(a), "-map", "[after]", *side, str(b)], out=out)
        before, after = samples(a), samples(b)
    if abs((got := audio_seconds(out)) - seconds) > 0.01:
        raise RuntimeError(f"the mix lasts {got:.2f} s instead of {seconds:.2f} s")
    n = min(len(on), len(before), len(after))
    was, now = (float(np.sum(x[:n][on[:n]] ** 2)) for x in (before, after))
    return {"voice_gain_db": round(gain, 2), "voiced_s": round(float(on.sum()) / rate, 2), "ducked_db": round(10 * np.log10(was / now), 2) if was > 0 and now > 0 else None}


def master(source, out, lufs: float = -14.0, max_peak: float = -1.0) -> dict:
    """Bring a mix to the target. The limiter works at 4x rate, so peaks between samples are caught. Measured on an AAC copy, like the film."""
    gain, limit = 0.0, max_peak - 1
    with tempfile.TemporaryDirectory() as t:
        copy = Path(t) / "check.mp4"
        for _ in range(8):
            chain = f"volume={gain:.3f}dB,aresample={4 * RATE},alimiter=limit={10 ** (limit / 20):.5f}:attack=2:release=60:level=disabled,aresample={RATE}"
            run([tool("ffmpeg"), "-v", "error", "-y", "-i", str(source), "-af", chain, "-c:a", "pcm_s24le", "-ac", "2", str(out)], out=out)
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
