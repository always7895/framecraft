"""Sound master: a synthesized score with a hit on every cut, music that steps back under a voice, gain and limiting to a loudness target, measured
after AAC encoding."""
from __future__ import annotations

import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field, model_validator

from reelforge.audio.sfx_synth import KIND_MATERIAL, SfxKind, synthesize_sfx
from reelforge.audio.voiceover import Ducking
from reelforge.backends.base import Quiet, SourceRef
from reelforge.media import AudioDurationMismatchError, Encoder, audio_seconds, run, tool
from reelforge.qa.audio_realism_gate import CEILINGS, analyze_waveform, check_foley, resolve_material
from reelforge.qa.vqa_gate import loudness

RATE = 48000
VOICE_DB = -20.0  # RMS of the voice while it speaks, before the master gain
ScoreMood = Literal["neutral", "epic_brass_pad", "upbeat_pulse", "airy_acoustic", "playful_pluck"]
SCORE_MOODS: tuple[str, ...] = ("neutral", "epic_brass_pad", "upbeat_pulse", "airy_acoustic", "playful_pluck")


class ShotFoley(Quiet):
    """One Foley cue attached to a shot or time offset: either an sfx_synth preset or a provided audio stem."""
    kind: SfxKind | None = None
    source: SourceRef | None = None
    material: str = ""
    at_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    seconds: float = Field(default=0.5, ge=0.1, le=10.0, allow_inf_nan=False)
    gain_dbfs: float | None = Field(default=None, ge=-60.0, le=0.0, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    shot_id: str | None = None
    source_name: str = ""
    NEW: ClassVar[frozenset[str]] = frozenset({"shot_id", "source_name"})

    @model_validator(mode="after")
    def _check(self):
        if (self.kind is None) == (self.source is None):
            raise ValueError("ShotFoley needs either kind or source, not both")
        if self.material:
            resolve_material(self.material)
        return self


def _load_stereo_f32(path: Path) -> np.ndarray:
    """Load an audio file as 48 kHz stereo float32 samples of shape (n, 2)."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                if w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() in (1, 2):
                    raw = w.readframes(w.getnframes())
                    x = np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()).astype(np.float32) / 32768.0
                    return np.repeat(x, 2, axis=1) if w.getnchannels() == 1 else x
        except (wave.Error, EOFError):
            pass
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(p), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2).copy()


def _load_mono_f32(path: Path) -> np.ndarray:
    """Load an audio file as 48 kHz mono float32 samples."""
    return _load_stereo_f32(path).mean(axis=1)


def _write_stereo_wav(path: Path, stereo: np.ndarray) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return out


def _score_mood(mood: ScoreMood, cuts: Sequence[int], n: int, t: np.ndarray, fps: int, rng: np.random.Generator) -> np.ndarray:
    """Pure-NumPy harmonic/envelope synthesis for non-neutral score moods."""
    if mood == "epic_brass_pad":
        # Deep D-minor brass fifths/octaves with warm slow swell and cinematic cut hits
        swell = 0.72 + 0.28 * np.sin(2 * np.pi * 0.18 * t)
        brass = sum(
            (np.sin(2 * np.pi * f * t + p) + 0.35 * np.sin(4 * np.pi * f * t + p) + 0.15 * np.sin(6 * np.pi * f * t)) * a
            for f, p, a in ((73.42, 0.0, 0.42), (110.0, 0.7, 0.30), (146.83, 1.4, 0.28), (174.61, 2.1, 0.20), (220.0, 2.8, 0.16))
        ) * 0.12 * swell
        wide = 0.03 * np.sin(2 * np.pi * 293.66 * t + 0.6 * np.sin(2 * np.pi * 0.3 * t))
        mix = np.stack([brass + wide, brass - wide])
        for c in cuts:
            at = round(c / fps * RATE)
            s = np.arange(min(RATE, n - at)) / RATE
            boom = 0.55 * np.sin(2 * np.pi * (40 * s + 14 * (1 - np.exp(-s * 12)))) * np.exp(-s * 3.8)
            warm = 0.16 * np.sin(2 * np.pi * 146.83 * s) * np.exp(-s * 4.5)
            mix[:, at:at + len(s)] += (boom + warm) * np.minimum(1, s * 600)
    elif mood == "upbeat_pulse":
        # Energetic 120 BPM rhythmic chord pulse + crisp 8th-note bass groove
        pulse = 0.45 + 0.55 * (0.5 - 0.5 * np.cos(2 * np.pi * 2.0 * t)) ** 1.4
        chord = sum(
            np.sin(2 * np.pi * f * t + p) * a
            for f, p, a in ((130.81, 0.0, 0.45), (196.0, 0.6, 0.32), (246.94, 1.2, 0.24), (329.63, 1.8, 0.20))
        ) * 0.14 * pulse
        eighth = (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2)) ** 2
        bass = 0.11 * np.sin(2 * np.pi * 65.41 * t) * eighth
        sparkle = 0.03 * np.sin(2 * np.pi * 523.25 * t) * eighth
        mix = np.stack([chord + bass + sparkle, chord + bass - sparkle])
        for c in cuts:
            at = round(c / fps * RATE)
            s = np.arange(min(RATE // 2, n - at)) / RATE
            kick = 0.42 * np.sin(2 * np.pi * (55 * s + 12 * (1 - np.exp(-s * 24)))) * np.exp(-s * 9)
            snap = 0.10 * rng.standard_normal(len(s)) * np.exp(-s * 55)
            mix[:, at:at + len(s)] += (kick + snap) * np.minimum(1, s * 1400)
    elif mood == "airy_acoustic":
        # Open G-major-9 shimmer with gentle fingerpicked arpeggio plucks
        bed = sum(
            np.sin(2 * np.pi * f * t + p) * a
            for f, p, a in ((98.0, 0.0, 0.36), (146.83, 0.9, 0.30), (220.0, 1.7, 0.24), (246.94, 2.5, 0.18))
        ) * 0.11 * (0.85 + 0.15 * np.sin(2 * np.pi * 0.22 * t))
        notes = (196.0, 246.94, 293.66, 369.99, 440.0, 369.99, 293.66, 246.94)
        step_s = 0.375
        arp_l = np.zeros(n, dtype=np.float64)
        arp_r = np.zeros(n, dtype=np.float64)
        idx = 0
        pos_s = 0.0
        while pos_s < n / RATE:
            at = round(pos_s * RATE)
            seg_n = min(round(0.45 * RATE), n - at)
            if seg_n <= 0:
                break
            s = np.arange(seg_n) / RATE
            f0 = notes[idx % len(notes)]
            pluck = (np.sin(2 * np.pi * f0 * s) + 0.28 * np.sin(4 * np.pi * f0 * s) * np.exp(-s * 12)) * np.exp(-s * 6.5) * np.minimum(1, s * 350)
            pan = 0.65 if idx % 2 == 0 else 0.35
            arp_l[at:at + seg_n] += 0.11 * pan * pluck
            arp_r[at:at + seg_n] += 0.11 * (1.0 - pan) * pluck
            idx += 1
            pos_s += step_s
        mix = np.stack([bed + arp_l, bed + arp_r])
        for c in cuts:
            at = round(c / fps * RATE)
            s = np.arange(min(RATE // 2, n - at)) / RATE
            chime = 0.10 * np.sin(2 * np.pi * 587.33 * s) * np.exp(-s * 8) * np.minimum(1, s * 500)
            mix[:, at:at + len(s)] += chime
    else:
        # playful_pluck: warm bouncy C-major pad + gentle pentatonic plucks + crisp cut hits
        pad = sum(
            np.sin(2 * np.pi * f * t + p) * a
            for f, p, a in ((130.81, 0.0, 0.42), (196.0, 0.8, 0.28), (261.63, 1.6, 0.22), (329.63, 2.4, 0.16))
        ) * 0.12 * (0.85 + 0.15 * np.sin(2 * np.pi * 0.5 * t))
        melody = (261.63, 329.63, 392.0, 440.0, 523.25, 440.0, 392.0, 293.66)
        step_s = 0.5
        left = pad.copy()
        right = pad.copy()
        idx = 0
        pos_s = 0.0
        while pos_s < n / RATE:
            at = round(pos_s * RATE)
            seg_n = min(round(0.42 * RATE), n - at)
            if seg_n <= 0:
                break
            s = np.arange(seg_n) / RATE
            fm = melody[idx % len(melody)]
            pluck = (np.sin(2 * np.pi * fm * s) + 0.18 * np.sin(4 * np.pi * fm * s) * np.exp(-s * 14)) * np.exp(-s * 7.5) * np.minimum(1.0, s / 0.025)
            pan = 0.60 if idx % 2 == 0 else 0.40
            left[at:at + seg_n] += 0.075 * pan * pluck
            right[at:at + seg_n] += 0.075 * (1.0 - pan) * pluck
            idx += 1
            pos_s += step_s
        mix = np.stack([left, right])
        for c in cuts:
            at = round(c / fps * RATE)
            s = np.arange(min(RATE // 2, n - at)) / RATE
            pop = 0.48 * np.sin(2 * np.pi * (62 * s + 18 * (1 - np.exp(-s * 22)))) * np.exp(-s * 7)
            wood = 0.16 * np.sin(2 * np.pi * (380 * s + 140 * (1 - np.exp(-s * 30)))) * np.exp(-s * 14)
            snap = 0.10 * rng.standard_normal(len(s)) * np.exp(-s * 50)
            mix[:, at:at + len(s)] += (pop + wood + snap) * np.minimum(1, s * 1400)
    fade_in = np.minimum(1.0, np.arange(n) / (0.02 * RATE))
    fade_out = np.minimum(1.0, (n - np.arange(n)) / (0.15 * RATE))
    return mix * fade_in * fade_out


def score(cuts: Sequence[int], total: int, fps: int, out, seed: int = 0, mood: ScoreMood = "neutral") -> Path:
    """Original placeholder score as a stereo WAV: soft chord, pulse and one hit per cut. cuts: first frame of every shot."""
    if mood not in SCORE_MOODS:
        raise ValueError(f"unknown score mood {mood!r}; choose {', '.join(SCORE_MOODS)}")
    n = round(total / fps * RATE)
    t = np.arange(n) / RATE
    rng = np.random.default_rng(seed)
    if mood == "neutral":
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
    else:
        mix = _score_mood(mood, cuts, n, t, fps, rng)
    with wave.open(str(out), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(mix.T, -1, 1) * 32767).astype("<i2").tobytes())
    return Path(out)


def mix_foley(
    bed_wav: Path | str | None,
    cues: Sequence[ShotFoley | dict[str, Any]],
    out_wav: Path | str,
    *,
    total_s: float,
    fps: int = 24,
    foley_out: Path | str | None = None,
) -> dict[str, Any]:
    """Synthesize (via sfx_synth) or load declared Foley stems, clamp gain below audio_realism_gate ceilings, and mix into bed_wav."""
    if total_s <= 0:
        raise ValueError("total_s must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    n = max(1, round(total_s * RATE))
    if bed_wav is not None:
        src_bed = _load_stereo_f32(Path(bed_wav))
        bed = np.zeros((n, 2), dtype=np.float32)
        take = min(len(src_bed), n)
        bed[:take] = src_bed[:take]
    else:
        bed = np.zeros((n, 2), dtype=np.float32)

    foley_track = np.zeros((n, 2), dtype=np.float32)
    cue_meta: list[dict[str, Any]] = []
    for raw_cue in cues:
        cue = raw_cue if isinstance(raw_cue, ShotFoley) else ShotFoley.model_validate(raw_cue)
        material = resolve_material(cue.material) if cue.material else (KIND_MATERIAL[cue.kind] if cue.kind else "crisp_contact")
        limits = CEILINGS[material]
        max_rms_db = limits["max_rms_dbfs"] - 0.5
        max_peak_db = limits["max_peak_dbfs"] - 0.5
        clamped = False

        if cue.gain_dbfs is not None and cue.gain_dbfs > max_rms_db:
            clamped = True
        target_db = min(cue.gain_dbfs, max_rms_db) if cue.gain_dbfs is not None else None

        if cue.kind is not None:
            samples = synthesize_sfx(cue.kind, seconds=cue.seconds, seed=cue.seed, target_dbfs=target_db)
            src_name = cue.source_name or f"{cue.kind}.wav"
        else:
            assert cue.source is not None
            if errors := cue.source.errors():
                raise ValueError("; ".join(errors))
            samples = _load_mono_f32(cue.source.path)
            src_name = cue.source_name or cue.source.path.name
            if target_db is not None and len(samples) > 0:
                cur_rms = analyze_waveform(samples, RATE)["active_rms_dbfs"]
                if cur_rms > -110.0:
                    samples = samples * np.float32(10.0 ** ((target_db - cur_rms) / 20.0))

        if len(samples) > 0:
            metrics = analyze_waveform(samples, RATE)
            if metrics["active_rms_dbfs"] > max_rms_db:
                samples = samples * np.float32(10.0 ** ((max_rms_db - metrics["active_rms_dbfs"]) / 20.0))
                clamped = True
            peak_cap = float(10.0 ** (max_peak_db / 20.0))
            peak = float(np.max(np.abs(samples)))
            if peak > peak_cap:
                samples = samples * np.float32(peak_cap / peak)
                clamped = True

        gate = check_foley(material, samples=samples, sr=RATE, source_name=src_name)
        at = round(cue.at_s * RATE)
        if 0 <= at < n and len(samples) > 0:
            take = min(len(samples), n - at)
            foley_track[at:at + take, 0] += samples[:take]
            foley_track[at:at + take, 1] += samples[:take]

        cue_meta.append({
            "kind": cue.kind,
            "source": cue.source.path.name if cue.source else None,
            "shot_id": cue.shot_id,
            "material": material,
            "at_s": cue.at_s,
            "ceiling_rms_dbfs": limits["max_rms_dbfs"],
            "clamped": clamped,
            "realism_gate": gate,
        })

    out_path = _write_stereo_wav(Path(out_wav), bed + foley_track)
    foley_stem_path = _write_stereo_wav(Path(foley_out), foley_track) if foley_out is not None else None
    return {
        "out": str(out_path),
        "foley_stem": str(foley_stem_path) if foley_stem_path else None,
        "total_s": total_s,
        "fps": fps,
        "cue_count": len(cue_meta),
        "cues": cue_meta,
    }


def prepare_bed(
    source_wav: Path | str,
    out_wav: Path | str,
    *,
    total_s: float,
    loop: bool = False,
    fade_out_s: float = 0.6,
    seamless_loop: bool = False,
) -> Path:
    """Prepare a BGM bed of exact duration total_s with 40ms loop crossfade and smooth fade-out (0.6s normal, 40ms de-click for seamless_loop)."""
    src_path = Path(source_wav)
    if not src_path.is_file():
        raise FileNotFoundError(f"missing audio bed {src_path.name}")
    if total_s <= 0:
        raise ValueError("total_s must be positive")
    if fade_out_s < 0:
        raise ValueError("fade_out_s must be non-negative")

    src = _load_stereo_f32(src_path)
    src_n = len(src)
    if src_n == 0:
        raise ValueError("audio bed is empty")
    target_n = max(1, round(total_s * RATE))
    xfade_n = round(0.040 * RATE)  # 40ms crossfade / de-click window

    if loop and src_n < target_n:
        xf = min(xfade_n, src_n // 3)
        if xf > 0:
            u = np.linspace(0.0, 1.0, xf, dtype=np.float32)
            w_in = (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
            w_out = 1.0 - w_in
            buf = src.copy()
            while len(buf) < target_n:
                overlap = buf[-xf:] * w_out + src[:xf] * w_in
                buf = np.concatenate([buf[:-xf], overlap, src[xf:]], axis=0)
            out = buf[:target_n].copy()
        else:
            reps = (target_n + src_n - 1) // src_n
            out = np.tile(src, (reps, 1))[:target_n].copy()
    elif src_n >= target_n:
        out = src[:target_n].copy()
    else:
        out = np.zeros((target_n, 2), dtype=np.float32)
        out[:src_n] = src

    eff_fade_s = 0.040 if seamless_loop else float(fade_out_s)
    fade_n = min(round(eff_fade_s * RATE), target_n)
    if fade_n > 1:
        ramp_out = (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, fade_n, dtype=np.float32))))[:, None]
        out[-fade_n:] *= ramp_out
    if seamless_loop:
        declick_in = min(xfade_n, target_n // 2)
        if declick_in > 1:
            ramp_in = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, declick_in, dtype=np.float32))))[:, None]
            out[:declick_in] *= ramp_in

    return _write_stereo_wav(Path(out_wav), out)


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
