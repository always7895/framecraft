"""When each word of a recording is spoken. Recognized text is never shown; see words.py.

faster-whisper is optional: pip install faster-whisper. It downloads its model on first use. Without it the times are estimated from the script and
words.json says so.
"""
from __future__ import annotations

import importlib.util
import re

import numpy as np

from framecraft.backends.base import BackendError
from framecraft.media import run, tool

from .words import Word, agreement, align_script_to_asr_words, estimate_words

RATE = 16000  # what Whisper models expect
MIN_AGREEMENT = 0.3  # below this the recording says something else, or nothing


def language(script: str) -> str | None:
    """Enough to keep short Chinese, Japanese and Korean lines from being taken for another language. None: the model decides."""
    return "ja" if re.search("[\u3040-\u30ff]", script) else "ko" if re.search("[\uac00-\ud7a3]", script) else "zh" if re.search("[\u4e00-\u9fff]", script) else None


def samples(audio) -> np.ndarray:
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(audio), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, "<f4")


def sounding(x: np.ndarray) -> tuple[float, float]:
    """Start and end in seconds without the silence around the speech. All of it when everything is silent."""
    on = np.flatnonzero(np.abs(x) > max(0.003, np.abs(x).max(initial=0) * 0.03))
    return (float(on[0] / RATE), float((on[-1] + 1) / RATE)) if len(on) > RATE * 0.05 else (0.0, len(x) / RATE)


class ScriptTimingEstimator:
    timing_source = "script_estimated"

    def words(self, script: str, audio, segment_id: str = "voice") -> list[Word]:
        return estimate_words(script, segment_id, *sounding(samples(audio)))


class FasterWhisperAligner:
    timing_source = "faster_whisper"

    def __init__(self, model: str = "small"):
        self.name, self._model = model, None

    @staticmethod
    def installed() -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def words(self, script: str, audio, segment_id: str = "voice") -> list[Word]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise BackendError("faster-whisper is not installed: pip install faster-whisper, or use align: estimated") from e
        self._model = self._model or WhisperModel(self.name, device="cpu", compute_type="int8")  # short clips; "auto" picks a GPU even when its libraries are missing
        # decoded here: faster-whisper 1.2.1 cannot open files with a current PyAV
        sound = samples(audio)
        parts, _ = self._model.transcribe(sound, language=language(script), word_timestamps=True)
        heard = [(w.word, w.start, w.end) for p in parts for w in p.words or ()]
        if (share := agreement(script, (w[0] for w in heard))) < MIN_AGREEMENT:
            raise BackendError(f"{segment_id}: only {share:.0%} of the script was recognized; is this the right recording?")
        return align_script_to_asr_words(script, heard, segment_id, 0.0, len(sound) / RATE)
