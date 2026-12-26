"""When each word of a recording is spoken. Recognized text is never shown; see words.py.

faster-whisper is optional: pip install faster-whisper. It downloads its model on first use. Without it the times are estimated from the script and
words.json says so.
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from reelforge import memory
from reelforge.backends.base import BackendError
from reelforge.media import run, tool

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
        self._proc: subprocess.Popen | None = None
        self._proc_log = None
        self._proc_model: str = ""

    @staticmethod
    def installed() -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def _effective_model(self) -> str:
        """Under low-memory Tier 0, auto-downshift default 'small' to 'tiny' (int8) to keep RSS bounded."""
        return "tiny" if memory.low() and self.name == "small" else self.name

    def close(self) -> None:
        """Terminate persistent JSONL child worker and close all pipes/logs so CTranslate2 RSS returns 100% to OS."""
        p, self._proc = self._proc, None
        log, self._proc_log = self._proc_log, None
        self._proc_model = ""
        if p is not None:
            try:
                if p.stdin:
                    p.stdin.close()
                p.wait(timeout=5)
            except Exception:
                p.kill()
                p.wait(timeout=5)
            finally:
                for stream in (p.stdout, p.stderr):
                    if stream is not None and hasattr(stream, "close"):
                        try:
                            stream.close()
                        except OSError:
                            pass
        if log is not None:
            try:
                log.close()
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def words(self, script: str, audio, segment_id: str = "voice") -> list[Word]:
        return self._apart(script, audio, segment_id) if memory.low() else self.recognize(script, audio, segment_id)

    def _ensure_child(self, model_name: str) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None and self._proc_model == model_name:
            return self._proc
        self.close()
        env = os.environ | {"PYTHONPATH": os.pathsep.join(x for x in (str(Path(__file__).resolve().parents[2]), os.environ.get("PYTHONPATH")) if x)}
        # Redirect stderr to a temp file (prevents OS pipe buffer deadlock on multi-segment runs)
        log = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(
                [sys.executable, "-P", "-c", "from reelforge.audio.asr import child; child()"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=log,
                env=env,
            )
        except Exception:
            log.close()
            raise
        self._proc = proc
        self._proc_log = log
        self._proc_model = model_name
        return proc

    def _apart(self, script: str, audio, segment_id: str) -> list[Word]:
        """recognize() in a single reusable JSONL child process: loads model once and returns 100% RSS on close()."""
        model_name = self._effective_model()
        proc = self._ensure_child(model_name)
        assert proc.stdin is not None and proc.stdout is not None
        ask = json.dumps({"model": model_name, "script": script, "audio": str(Path(audio).resolve()), "segment_id": segment_id}) + "\n"
        try:
            proc.stdin.write(ask.encode("utf-8"))
            proc.stdin.flush()
            line = proc.stdout.readline()
        except OSError as e:
            self.close()
            raise BackendError(f"speech recognition worker failed: {e}") from None
        if not line:
            err = ""
            if self._proc_log is not None:
                try:
                    self._proc_log.seek(0)
                    err = self._proc_log.read().decode("utf-8", "replace")[-300:]
                except OSError:
                    err = ""
            rc = proc.wait(timeout=5)
            self.close()
            raise BackendError(f"speech recognition ended with code {rc}: {err}")
        answer = json.loads(line.decode("utf-8"))
        if "error" in answer:
            raise BackendError(answer["error"])
        return [Word(**w) for w in answer["words"]]

    def recognize(self, script: str, audio, segment_id: str = "voice") -> list[Word]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise BackendError("faster-whisper is not installed: pip install faster-whisper, or use align: estimated") from e
        model_name = self._effective_model()
        self._model = self._model or WhisperModel(model_name, device="cpu", compute_type="int8")  # short clips; "auto" picks a GPU even when its libraries are missing
        # decoded here: faster-whisper 1.2.1 cannot open files with a current PyAV
        sound = samples(audio)
        parts, _ = self._model.transcribe(sound, language=language(script), word_timestamps=True)
        heard = [(w.word, w.start, w.end) for p in parts for w in p.words or ()]
        if (share := agreement(script, (w[0] for w in heard))) < MIN_AGREEMENT:
            raise BackendError(f"{segment_id}: only {share:.0%} of the script was recognized; is this the right recording?")
        return align_script_to_asr_words(script, heard, segment_id, 0.0, len(sound) / RATE)


def child() -> None:
    """Persistent JSONL side of _apart(): isolates stdout protocol channel and keeps Whisper loaded until stdin closes."""
    # Isolate protocol FD 1 so noisy C++/library prints to stdout go to stderr instead of corrupting JSONL
    sink = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    aligners: dict[str, FasterWhisperAligner] = {}
    try:
        for raw_line in sys.stdin.buffer:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                q = json.loads(raw_line)
                m = q["model"]
                al = aligners.get(m)
                if al is None:
                    al = FasterWhisperAligner(m)
                    aligners[m] = al
                answer = {"words": [w.model_dump() for w in al.recognize(q["script"], q["audio"], q["segment_id"])]}
            except BackendError as e:
                answer = {"error": str(e)}
            except Exception as e:
                answer = {"error": f"{type(e).__name__}: {e}"[:400]}
            sink.write(json.dumps(answer) + "\n")
            sink.flush()
    finally:
        sink.close()
