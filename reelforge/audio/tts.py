"""Where a voice comes from. No speech engine is part of ReelForge: each one runs as its own program, with its own licence.

prerecorded   a sound file you provide
external      your own command, from REELFORGE_TTS_COMMAND: a JSON list such as ["my-tts", "--text={text}", "--voice={voice}", "--speed={speed}", "{out_wav}"]
kokoro        Kokoro-82M in a separate Python environment, REELFORGE_KOKORO_PYTHON
breezyvoice   the voice of "reelforge voice install", see voice_setup.py. It needs no setting
silent        silence of a plausible length, for tests and layout

Other packages add voices through the entry point group reelforge.tts, see reelforge/plugins.py.

Both settings can also stand in voice.json in the folder REELFORGE_STATE_DIR (~/.reelforge), as tts_command and kokoro_python. They are never read
from a brief: a brief may come from somebody else, and a command in it would run on your machine.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import unicodedata
import wave
from abc import ABC, abstractmethod
from pathlib import Path

from reelforge.backends.base import BackendError, SourceRef
from reelforge.media import run, sha256_file, tool

from .words import speech_seconds

RATE = 48000
FIELDS = re.compile(r"\{(text|out_wav|voice|speed)\}")
RUNNER = Path(__file__).with_name("kokoro_runner.py")
BREEZY_RUNNER = Path(__file__).with_name("breezy_runner.py")
DEFAULT_VOICE = "female_tw"  # chosen by measurement, see docs/VOICE.md


def setting(env: str, key: str) -> str | list[str] | None:
    """The environment comes first, then voice.json."""
    if value := os.environ.get(env):
        return value
    from reelforge.publish.receipts import state_dir
    f = state_dir() / "voice.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8")).get(key)
    except (ValueError, AttributeError) as e:
        raise BackendError("voice.json is not a JSON object") from e


class TTSProvider(ABC):
    name: str
    rights: dict[str, str] = {}  # what is known about the sound, for provenance.json; empty means unknown

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        """Why this provider cannot speak here. Offline and free."""
        return []

    def key(self) -> object:
        """What decides the sound besides text, voice and speed. Part of the cache key."""
        return None

    @abstractmethod
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        """Write the sound to out in any format, or return the file that has it."""

    def speak(self, text: str, out, voice: str = "", speed: float = 1.0) -> Path:
        """Write the speech as a 48 kHz mono WAV."""
        if errors := self.errors(voice, speed):
            raise BackendError(f"{self.name}: {'; '.join(errors)}")
        out = Path(out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = out.with_suffix(".raw.wav")
        raw.unlink(missing_ok=True)
        try:
            made = self._make(text, raw, voice, speed) or raw
            if not made.is_file() or not made.stat().st_size:
                raise BackendError(f"{self.name}: ended without an error, but wrote no sound file")
            run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(made), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", str(out)])
        finally:
            raw.unlink(missing_ok=True)
        return out


def _program(cmd: list[str], name: str, stdin: bytes | None = None, timeout: float = 900) -> None:
    """Start a program directly, never through a shell."""
    try:
        p = subprocess.run(cmd, input=stdin if stdin is not None else b"", capture_output=True, timeout=timeout)
    except (OSError, ValueError) as e:
        raise BackendError(f"{name}: cannot start the program: {type(e).__name__}") from e
    except subprocess.TimeoutExpired as e:
        raise BackendError(f"{name}: no result after {timeout:g} s") from e
    if p.returncode:
        raise BackendError(f"{name}: ended with code {p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[-400:]}")


class ExternalCLITTSProvider(TTSProvider):
    """Runs a command of yours. Each item of the list stays one argument, whatever the text contains."""
    name = "external"

    def __init__(self, command: list[str] | str | None = None):
        command = command if command is not None else setting("REELFORGE_TTS_COMMAND", "tts_command")
        if isinstance(command, str):
            try:
                command = json.loads(command)
            except ValueError:
                command = [command]
        self.command = command if isinstance(command, list) and all(isinstance(x, str) for x in command) else []

    def key(self) -> object:
        return self.command

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        if not self.command:
            return ['no command: set REELFORGE_TTS_COMMAND to a JSON list such as ["my-tts", "--text={text}", "{out_wav}"]']
        used = set(FIELDS.findall(" ".join(self.command[1:])))
        out = [f"the command has no {{{x}}}" for x in ("text", "out_wav") if x not in used]
        if "voice" in used and not voice:
            out.append("the command needs a voice, and the segment names none")
        out += [f"the segment sets {x}, and the command has no {{{x}}}" for x, given in (("voice", voice), ("speed", speed != 1)) if given and x not in used]
        program = shutil.which(self.command[0])
        if not program:
            out.append(f"program not found: {Path(self.command[0]).name}")
        elif Path(program).suffix.lower() in (".bat", ".cmd"):  # Windows runs these through cmd.exe, which would interpret the text
            out.append("a .bat or .cmd file cannot take text safely; name the program it starts")
        return out

    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        values = {"text": text, "out_wav": str(out), "voice": voice, "speed": f"{speed:g}"}
        if text.startswith("-") and "{text}" in self.command:
            raise BackendError('external: the text starts with "-", which the program would take for an option; write "--text={text}" in the command')
        # one pass, so a "{voice}" inside the text stays text
        args = [FIELDS.sub(lambda m: values[m[1]], x) for x in self.command[1:]]
        _program([shutil.which(self.command[0]), *args], self.name)


class KokoroSubprocessTTSProvider(TTSProvider):
    name = "kokoro"
    # the model card; the grapheme-to-phoneme tools in that environment have their own licences
    rights = {"license_id": "Apache-2.0", "license_url": "https://huggingface.co/hexgrad/Kokoro-82M", "commercial_use": "allowed"}

    def __init__(self, python: str | None = None):
        self.python = python or setting("REELFORGE_KOKORO_PYTHON", "kokoro_python")

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        out = []
        if not self.python:
            out.append("needs its own Python environment. Create one, run \"pip install kokoro\" in it, and set REELFORGE_KOKORO_PYTHON to its python program")
        elif not Path(str(self.python)).is_file():
            out.append("REELFORGE_KOKORO_PYTHON (or kokoro_python in voice.json) names a file that does not exist")
        if not re.fullmatch(r"[a-z]{2}_[a-z0-9]+", voice):
            out.append("needs a voice such as af_heart (English) or zf_xiaobei (Mandarin)")
        return out

    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        # -I: neither this folder nor PYTHONPATH reaches the other environment. ASCII JSON on stdin does not depend on its code page.
        _program([str(self.python), "-I", str(RUNNER)], self.name, json.dumps({"text": text, "voice": voice, "speed": speed, "out": str(out)}).encode())


class Engine:
    """A speech program that loads its model once and answers one JSON line per request until it is closed."""

    def __init__(self, cmd: list[str], name: str, *, env: dict[str, str] | None = None):
        self.name, self.log, self.lines = name, tempfile.TemporaryFile(), queue.Queue()
        try:
            self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)
        except OSError as e:
            self.log.close()
            raise BackendError(f"{name}: cannot start the program: {type(e).__name__}") from e
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self.lines.put(line)
        self.lines.put(b"")

    def answer(self, timeout: float = 900) -> dict:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise BackendError(f"{self.name}: no result after {timeout:g} s") from None
        try:
            return json.loads(line)
        except ValueError:  # it ended, or it wrote something else
            code = self.close()
            self.log.seek(0)
            raise BackendError(f"{self.name}: ended with code {code}: {self.log.read().decode('utf-8', 'replace').strip()[-400:]}") from None

    def ask(self, job: dict) -> dict:
        try:
            self.process.stdin.write(json.dumps(job).encode() + b"\n")
            self.process.stdin.flush()
        except OSError:
            pass  # it ended; answer() says why
        r = self.answer()
        if "error" in r:
            raise BackendError(f"{self.name}: {r['error']}")
        return r

    def close(self) -> int:
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            return self.process.wait(5)
        except subprocess.TimeoutExpired:
            self.process.kill()
            return self.process.wait()


_engine: Engine | None = None
_engine_lock = threading.RLock()


def close_engine() -> None:
    """Frees the memory of the voice. The next text loads the model again."""
    global _engine
    with _engine_lock:
        if _engine:
            _engine.close()
        _engine = None


atexit.register(close_engine)


class BreezyVoiceTTSProvider(TTSProvider):
    name = "breezyvoice"
    rights = {"license_id": "Apache-2.0", "license_url": "https://huggingface.co/gnehs/BreezyVoice-ONNX", "commercial_use": "allowed"}

    def key(self) -> object:
        from . import voice_setup
        return [voice_setup.version(), sha256_file(BREEZY_RUNNER), sha256_file(voice_setup.OWN_VOICE), DEFAULT_VOICE]

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        from . import voice_setup
        out = [] if voice_setup.installed() else ["the voice is not installed; run reelforge voice install"]
        return out + ([f"no voice {voice}; choose {' or '.join(voice_setup.VOICES)}"] if voice and voice not in voice_setup.VOICES else [])

    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        global _engine
        from . import voice_setup
        if other := foreign(text):
            raise BackendError(f"{self.name}: speaks Mandarin and English, and the text has {other!r}; use another provider for this language")
        with _engine_lock:
            if _engine is None or _engine.process.poll() is not None:
                from reelforge import memory
                child_env = ({**os.environ, "REELFORGE_MEMORY_PROFILE": "low"} if memory.low() else None)
                _engine = Engine([str(voice_setup.python()), "-I", str(BREEZY_RUNNER), str(voice_setup.root() / "model")], self.name, env=child_env)
                _engine.answer()  # it is ready
            _engine.ask({"text": text, "voice": voice or DEFAULT_VOICE, "speed": speed, "out": str(out)})


def foreign(text: str) -> str:
    """The first letter that is neither Chinese nor English, or "". Bopomofo counts as foreign: the voice does not read it."""
    return next((c for c in text if c.isalpha() and not c.isascii() and not unicodedata.name(c, "").startswith(("CJK", "FULLWIDTH LATIN"))), "")


class PrerecordedAudioProvider(TTSProvider):
    name = "prerecorded"

    def __init__(self, source: SourceRef | str | Path):
        self.source = SourceRef.model_validate(source)

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        return self.source.errors()

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path:
        return self.source.path


class SilentStubTTSProvider(TTSProvider):
    name = "silent"
    rights = {"commercial_use": "allowed"}

    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        with wave.open(str(out), "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(RATE)
            f.writeframes(bytes(2 * round(speech_seconds(text, speed) * RATE)))


PROVIDERS: dict[str, type[TTSProvider]] = {c.name: c for c in (ExternalCLITTSProvider, KokoroSubprocessTTSProvider, BreezyVoiceTTSProvider, SilentStubTTSProvider)}

# Register HTTP TTS adapters (Kokoro-FastAPI, Chatterbox, F5-TTS) into PROVIDERS.
import reelforge.audio.tts_adapters  # noqa: E402, F401
