"""Cut the silence out of a talk. Offline: loudness only, no speech model.

  framecraft trim-silence FILM.mp4 --out DIR [--words words.json] [--threshold-db -40] [--min-silence 0.5] [--pad 0.1]

Writes film.mp4, audio.wav, words.json (with --words), timeline.json and trim_report.json. All of them come from one list of kept frames, so picture,
sound and words cannot drift apart. timeline.json makes the same cuts on the untouched film: assemble it with captions, or export it to an editor.

A word of words.json is never cut, also where the sound under it is below the threshold: it keeps its text and its length and only moves.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import wave
from bisect import bisect_right
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np

from framecraft.audio.words import Word, Words
from framecraft.media import Encoder, atomic_write_json, audio_seconds, decode, probe, run, tool
from framecraft.post.master_assembler import Cut, Timeline

from .reframe import _steady

RATE = 48000
WINDOW = RATE // 100  # one level per 10 ms
FADE = RATE * 3 // 1000  # a join inside room noise clicks without it
NEAR = 1e-6  # a time that lies on a frame edge stays there in spite of floating point


class Run(NamedTuple):
    """Frames that stay together."""
    first: int  # in the original
    count: int
    at: int     # first frame in the trimmed film


def silences(wav: Path, threshold_db: float, min_silence_s: float) -> list[tuple[float, float]]:
    """(start, end) in seconds of everything that stays below the threshold (RMS, dBFS) for long enough. Of a stereo sound the louder side counts."""
    quiet, thresh = [], 10 ** (threshold_db / 10)
    with wave.open(str(wav), "rb") as f:
        ch = f.getnchannels()
        while raw := f.readframes(WINDOW * 6000):
            x = np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32) / 32768
            full = (len(x) // WINDOW) * WINDOW
            if full:
                w = x[:full].reshape(-1, WINDOW, ch)
                quiet.append((w * w).mean(axis=1).max(axis=1) < thresh)
            if full < len(x):
                tail = x[full:]
                quiet.append(np.array([(tail * tail).mean(axis=0).max() < thresh], dtype=bool))
    if not quiet:
        return []
    edges = np.flatnonzero(np.diff(np.r_[False, np.concatenate(quiet), False].astype(int)))
    return [(a * WINDOW / RATE, b * WINDOW / RATE) for a, b in edges.reshape(-1, 2).tolist() if (b - a) * WINDOW / RATE >= min_silence_s - NEAR]


def keep(quiet: Iterable[tuple[float, float]], frames: int, fps: Fraction, pad_s: float, words: Iterable[Word] = ()) -> tuple[list[Run], int]:
    """The frames that stay, and how many silent ones stay only because a word covers them. Sound next to a silence keeps pad_s of it."""
    gone, total = np.zeros(frames, bool), float(frames / fps)
    for a, b in quiet:
        a, b = a + pad_s if a > 0 else 0.0, b - pad_s if b < total - WINDOW / RATE else total
        gone[math.ceil(a * fps - NEAR):max(0, math.floor(b * fps + NEAR))] = True
    before = int(gone.sum())
    for w in words:
        f0 = min(max(0, math.floor(w.start_s * fps + NEAR)), frames - 1)
        f1 = min(frames, max(f0 + 1, math.ceil(w.end_s * fps - NEAR)))
        gone[f0:f1] = False
    if gone.all():
        raise ValueError("everything is below the threshold; lower --threshold-db")
    edges, runs, at = np.flatnonzero(np.diff(np.r_[True, gone, True].astype(int))), [], 0
    for a, b in edges.reshape(-1, 2).tolist():
        runs.append(Run(a, b - a, at))
        at += b - a
    return runs, before - int(gone.sum())


def retime(words: Words, runs: list[Run], fps: Fraction) -> Words:
    """Every word moves with the frames it is spoken in. Texts, lengths and captions stay."""
    end, out = float((runs[-1].at + runs[-1].count) / fps), []
    starts = [r.first for r in runs]
    last_frame = runs[-1].first + runs[-1].count - 1
    for w in words.words:
        frame = min(max(0, math.floor(w.start_s * fps + NEAR)), last_frame)
        idx = bisect_right(starts, frame) - 1
        if idx < 0 or frame >= runs[idx].first + runs[idx].count:
            raise ValueError(f"word {w.word!r} at frame {frame} is not covered by any kept run")
        r = runs[idx]
        by = float((r.at - r.first) / fps)
        ns = round(min(max(0.0, w.start_s + by), max(0.0, end - 1e-4)), 6)
        ne = round(min(max(ns + 1e-4, w.end_s + by), end), 6)
        out.append(w.model_copy(update={"start_s": ns, "end_s": ne}))
    return Words(timing_source=words.timing_source, text_source=words.text_source, words=tuple(out))


def _cut_sound(source: Path, runs: list[Run], fps: Fraction, out: Path) -> None:
    """The runs of the sound. Every join is counted from the start of the film, so rounding to samples does not add up."""
    def sample(frame: int) -> int:
        return round(frame / fps * RATE)

    with wave.open(str(source), "rb") as f, wave.open(str(out), "wb") as g:
        n, ends = f.getnchannels(), f.getnframes()
        g.setparams((n, 2, RATE, 0, "NONE", ""))
        for i, r in enumerate(runs):
            size = sample(r.at + r.count) - sample(r.at)
            f.setpos(min(sample(r.first), ends))
            x = np.frombuffer(f.readframes(size), "<i2").reshape(-1, n).astype(np.float32)
            x = np.pad(x, ((0, size - len(x)), (0, 0)))
            ramp = np.linspace(0, 1, min(FADE, size), dtype=np.float32)[:, None]
            if r.first > 0:
                x[:len(ramp)] *= ramp
            if i < len(runs) - 1:
                x[size - len(ramp):] *= ramp[::-1]
            g.writeframes(np.rint(x).astype("<i2").tobytes())


def trim(video, out, *, words: Words | None = None, threshold_db: float = -40, min_silence_s: float = 0.5, pad_s: float = 0.1) -> dict:
    """Write the trimmed film with everything that belongs to it into the folder out."""
    video, out = Path(video), Path(out)
    if not (-100 <= threshold_db < 0 and 0 < min_silence_s < math.inf and 0 <= pad_s < math.inf):
        raise ValueError("threshold_db has to be from -100 to below 0, min_silence_s above 0 and pad_s not negative")
    film, sound = out / "film.mp4", out / "audio.wav"
    if video.resolve() in (film.resolve(), (out / "steady.mp4").resolve()):
        raise ValueError("the output would replace the film; choose another folder")
    if not words and (out / "words.json").exists():
        raise ValueError(f"{out.name} holds words.json of another run, which would not fit this film; give --words, or choose another folder")
    info = probe(video)
    if not info["channels"]:
        raise ValueError("the film has no sound, so there is no silence to find")
    out.mkdir(parents=True, exist_ok=True)
    source, info = _steady(video, info, out)
    fps, frames = Fraction(info["fps"]), info["frames"]
    length = float(frames / fps)
    if words and (late := next((w for w in words.words if w.start_s >= length - NEAR or w.end_s > length + Encoder.AUDIO_TOLERANCE_S), None)):
        raise ValueError(f"the word {late.word!r} ends at {late.end_s:g} s, the film at {length:.2f} s; these are the words of another film")
    with tempfile.TemporaryDirectory(dir=out) as t:
        whole = Path(t) / "whole.wav"
        run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0,aformat=channel_layouts=mono|stereo,apad",
             "-t", f"{length:.6f}", "-ar", str(RATE), "-c:a", "pcm_s16le", str(whole)])
        runs, spared = keep(silences(whole, threshold_db, min_silence_s), frames, fps, pad_s, words.words if words else ())
        _cut_sound(whole, runs, fps, sound)
    total, (w, h) = sum(r.count for r in runs), (info["width"] // 2 * 2, info["height"] // 2 * 2)
    with Encoder(film, w, h, fps, audio=sound, frames=total) as enc:
        for r in runs:
            for f in decode(source, w, h, start=r.first, count=r.count, fit="cover"):
                enc.write(f.tobytes())
    if (got := probe(film)["frames"]) != total:
        film.unlink()
        raise RuntimeError(f"the trimmed film has {got} frames, expected {total}")
    files, notes = ["film.mp4", "audio.wav"], []
    if words:
        atomic_write_json(out / "words.json", retime(words, runs, fps).model_dump(mode="json"))
        files.append("words.json")
    if fps.denominator == 1 and fps <= 60:
        cuts = tuple(Cut(id=f"part-{i:03d}", first=r.at, last=r.at + r.count - 1, source=source, trim=r.first) for i, r in enumerate(runs, 1))
        atomic_write_json(out / "timeline.json", Timeline(width=w, height=h, fps=int(fps), total_frames=total, cuts=cuts, audio=sound).model_dump(mode="json"))
        files.append("timeline.json")
    else:
        notes.append(f"no timeline.json: a timeline needs a whole frame rate up to 60, the film has {float(fps):.3f}")
    if source != video:
        notes.append("steady.mp4 is the film with a constant frame rate and upright pixels; timeline.json uses it")
    if spared:
        notes.append(f"{float(spared / fps):.2f} s below the threshold were kept, because words.json has a word there")
    r = {"source": video.name, "fps": info["fps"], "frames_before": frames, "frames": total, "removed_s": round(float((frames - total) / fps), 3),
         "settings": {"threshold_db": threshold_db, "min_silence_s": min_silence_s, "pad_s": pad_s}, "words": len(words.words) if words else 0,
         "sound_minus_picture_s": round(audio_seconds(film) - float(total / fps), 4), "kept": [{"first": r.first, "last": r.first + r.count - 1, "at": r.at} for r in runs],
         "files": files, "notes": notes}
    atomic_write_json(out / "trim_report.json", r)
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft trim-silence", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="folder for the results")
    ap.add_argument("--words", type=Path, help="words.json of the film; its times are moved along with the cuts")
    ap.add_argument("--threshold-db", type=float, default=-40, help="RMS level in dBFS below which it is silent")
    ap.add_argument("--min-silence", type=float, default=0.5, metavar="SECONDS", help="shorter pauses stay")
    ap.add_argument("--pad", type=float, default=0.1, metavar="SECONDS", help="silence that stays next to a sound")
    a = ap.parse_args(argv)
    try:
        if a.words and a.words.resolve() == (a.out / "words.json").resolve():
            raise ValueError("the output would replace words.json; choose another folder")
        words = Words.model_validate_json(a.words.read_bytes()) if a.words else None
        r = trim(a.video, a.out, words=words, threshold_db=a.threshold_db, min_silence_s=a.min_silence, pad_s=a.pad)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
