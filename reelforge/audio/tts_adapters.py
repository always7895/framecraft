"""Pluggable open-source TTS and video-to-Foley HTTP adapters (Kokoro-FastAPI, Chatterbox, F5-TTS, MMAudio).

Zero added runtime dependencies (stdlib urllib + wave). Enforces:
  - HTTPS or loopback (127.0.0.1 / localhost / ::1) endpoints only; redirects blocked via net_guard.
  - Local loopback GPU endpoints blocked when --no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1 is active.
  - Voice cloning (F5-TTS / Chatterbox ref_audio) refuses to run without explicit `consent_recorded=True`.
  - All outputs carry honest `provenance` (`commercial_use: "unknown"` unless explicitly declared by the human).
  - MMAudio video-to-Foley automatically checks generated Foley against `audio_realism_gate`.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from reelforge.backends.base import BackendError
from reelforge.backends.registry import local_gpu_disabled
from reelforge.media import sha256_file
from reelforge.net_guard import is_local, is_local_host, safe_opener
from reelforge.qa.audio_realism_gate import check_foley

from .tts import PROVIDERS, TTSProvider

MAX_AUDIO_BYTES = 128 * 1024 * 1024  # 128 MB safety cap
_open = safe_opener().open


def _safe_url(base_url: str, path: str, *, allow_local_gpu: bool = False) -> str:
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    local = is_local(url) or is_local_host(host)
    if local:
        if u.scheme not in ("http", "https"):
            raise BackendError(f"refused unsupported scheme {u.scheme}://{u.netloc}; use https:// or localhost")
        if local_gpu_disabled() and not allow_local_gpu:
            raise BackendError(
                f"blocked local loopback audio endpoint {u.scheme}://{u.netloc} while local GPU is disabled "
                "(--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)"
            )
        if u.scheme == "http" and not is_local_host(host):
            raise BackendError(f"refused insecure non-local endpoint {u.scheme}://{u.netloc}; use https:// or localhost")
        return url
    if u.scheme == "https":
        return url
    raise BackendError(f"refused insecure non-local endpoint {u.scheme}://{u.netloc}; use https:// or localhost")


def _post_audio(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 120.0) -> bytes:
    headers = {"Content-Type": "application/json", "Accept": "audio/wav, application/octet-stream"}
    if token_env and url.startswith("https://") and (tok := os.environ.get(token_env, "").strip()):
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers, method="POST")
    try:
        with _open(req, timeout=timeout) as r:
            data = r.read(MAX_AUDIO_BYTES + 1)
    except urllib.error.HTTPError as e:
        raise BackendError(f"audio service HTTP {e.code}") from None
    except urllib.error.URLError as e:
        raise BackendError(f"audio service unreachable: {e.reason}") from None
    if len(data) > MAX_AUDIO_BYTES:
        raise BackendError("audio response exceeded 128 MB safety cap")
    if not data:
        raise BackendError("audio service returned empty bytes")
    return data


class KokoroFastAPIProvider:
    """OpenAI-compatible Kokoro-FastAPI local/HTTPS TTS adapter (https://github.com/remsky/Kokoro-FastAPI)."""
    name = "kokoro_fastapi"
    rights = {"commercial_use": "unknown", "caveat": "check Kokoro model & voice pack licence"}

    def __init__(self, base_url: str | None = None, *, default_voice: str = "af_heart", allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_KOKORO_API_URL", "")).strip()
        self.default_voice = default_voice
        self.allow_local_gpu = bool(allow_local_gpu)

    def speak(self, text: str, out: Path, voice: str = "", speed: float = 1.0) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_KOKORO_API_URL for kokoro_fastapi")
        url = _safe_url(self.base_url, "/v1/audio/speech", allow_local_gpu=self.allow_local_gpu)
        raw = _post_audio(url, {
            "model": "kokoro",
            "input": text,
            "voice": voice or self.default_voice,
            "speed": float(speed),
            "response_format": "wav",
        }, token_env="REELFORGE_KOKORO_API_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {"provider": self.name, "path": str(out), "sha256": sha256_file(out), "rights": dict(self.rights)}


class ChatterboxTTSProvider:
    """Chatterbox open-source expressive TTS HTTP adapter (Resemble AI MIT)."""
    name = "chatterbox"
    rights = {"commercial_use": "unknown", "caveat": "Chatterbox code is MIT; verify voice reference consent"}

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_CHATTERBOX_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def speak(self, text: str, out: Path, voice: str = "", speed: float = 1.0, *, exaggeration: float = 0.5,
              ref_audio: Path | None = None, consent_recorded: bool = False) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_CHATTERBOX_URL for chatterbox")
        if ref_audio is not None and not consent_recorded:
            raise BackendError("voice cloning requires explicit consent_recorded=True")
        payload: dict[str, Any] = {"text": text, "voice": voice, "speed": float(speed), "exaggeration": float(exaggeration)}
        if ref_audio is not None:
            payload["ref_audio_b64"] = base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii")
        url = _safe_url(self.base_url, "/v1/tts", allow_local_gpu=self.allow_local_gpu)
        raw = _post_audio(url, payload, token_env="REELFORGE_CHATTERBOX_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {"provider": self.name, "path": str(out), "sha256": sha256_file(out), "rights": dict(self.rights)}


class F5TTSProvider:
    """F5-TTS zero-shot multilingual (Mandarin + English) HTTP adapter (default weights CC BY-NC 4.0)."""
    name = "f5_tts"
    rights = {
        "commercial_use": "forbidden",
        "license_id": "CC-BY-NC-4.0-weights",
        "caveat": "Default F5-TTS pretrained weights are CC BY-NC 4.0 (non-commercial) and require speaker consent",
    }

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_F5TTS_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def speak(self, text: str, out: Path, *, ref_audio: Path, ref_text: str, consent_recorded: bool = False, speed: float = 1.0) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_F5TTS_URL for f5_tts")
        if not consent_recorded:
            raise BackendError("F5-TTS voice cloning requires explicit consent_recorded=True before sending reference audio")
        if not ref_text.strip():
            raise BackendError("F5-TTS requires ref_text matching ref_audio")
        url = _safe_url(self.base_url, "/v1/synthesize", allow_local_gpu=self.allow_local_gpu)
        raw = _post_audio(url, {
            "gen_text": text,
            "ref_text": ref_text,
            "ref_audio_b64": base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii"),
            "speed": float(speed),
        }, token_env="REELFORGE_F5TTS_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {"provider": self.name, "path": str(out), "sha256": sha256_file(out), "rights": dict(self.rights)}


class KokoroFastAPITTSAdapter(TTSProvider):
    """TTSProvider wrapper around KokoroFastAPIProvider for tts.PROVIDERS['kokoro_fastapi']."""
    name = "kokoro_fastapi"
    rights = dict(KokoroFastAPIProvider.rights)

    def __init__(self, base_url: str | None = None, *, default_voice: str = "af_heart", allow_local_gpu: bool = False):
        self.client = KokoroFastAPIProvider(base_url, default_voice=default_voice, allow_local_gpu=allow_local_gpu)

    def key(self) -> object:
        return {"base_url": self.client.base_url, "default_voice": self.client.default_voice}

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        if not self.client.base_url:
            return ["set REELFORGE_KOKORO_API_URL for kokoro_fastapi"]
        try:
            _safe_url(self.client.base_url, "/v1/audio/speech", allow_local_gpu=self.client.allow_local_gpu)
        except BackendError as e:
            return [str(e)]
        return []

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        self.client.speak(text, out, voice=voice, speed=speed)
        return out


class ChatterboxTTSAdapter(TTSProvider):
    """TTSProvider wrapper around ChatterboxTTSProvider for tts.PROVIDERS['chatterbox']."""
    name = "chatterbox"
    rights = dict(ChatterboxTTSProvider.rights)

    def __init__(
        self,
        base_url: str | None = None,
        *,
        exaggeration: float = 0.5,
        ref_audio: Path | str | None = None,
        consent_recorded: bool = False,
        allow_local_gpu: bool = False,
    ):
        self.client = ChatterboxTTSProvider(base_url, allow_local_gpu=allow_local_gpu)
        self.exaggeration = float(exaggeration)
        self.ref_audio = Path(ref_audio) if ref_audio is not None else None
        self.consent_recorded = bool(consent_recorded)

    def key(self) -> object:
        return {
            "base_url": self.client.base_url,
            "exaggeration": self.exaggeration,
            "ref_audio": sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else "",
        }

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        out: list[str] = []
        if not self.client.base_url:
            out.append("set REELFORGE_CHATTERBOX_URL for chatterbox")
        else:
            try:
                _safe_url(self.client.base_url, "/v1/tts", allow_local_gpu=self.client.allow_local_gpu)
            except BackendError as e:
                out.append(str(e))
        if self.ref_audio is not None:
            if not self.consent_recorded:
                out.append("voice cloning requires explicit consent_recorded=True")
            if not self.ref_audio.is_file():
                out.append(f"missing ref_audio {self.ref_audio.name}")
        return out

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        self.client.speak(
            text,
            out,
            voice=voice,
            speed=speed,
            exaggeration=self.exaggeration,
            ref_audio=self.ref_audio,
            consent_recorded=self.consent_recorded,
        )
        return out


class F5TTSAdapter(TTSProvider):
    """TTSProvider wrapper around F5TTSProvider for tts.PROVIDERS['f5_tts']. Enforces explicit consent_recorded=True."""
    name = "f5_tts"
    rights = dict(F5TTSProvider.rights)

    def __init__(
        self,
        base_url: str | None = None,
        *,
        ref_audio: Path | str | None = None,
        ref_text: str | None = None,
        consent_recorded: bool = False,
        allow_local_gpu: bool = False,
    ):
        self.client = F5TTSProvider(base_url, allow_local_gpu=allow_local_gpu)
        ref_env = os.environ.get("REELFORGE_F5TTS_REF_AUDIO", "").strip()
        self.ref_audio = Path(ref_audio) if ref_audio is not None else (Path(ref_env) if ref_env else None)
        self.ref_text = (ref_text if ref_text is not None else os.environ.get("REELFORGE_F5TTS_REF_TEXT", "")).strip()
        self.consent_recorded = bool(consent_recorded)

    def key(self) -> object:
        return {
            "base_url": self.client.base_url,
            "ref_audio": sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else "",
            "ref_text": self.ref_text,
        }

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        out: list[str] = []
        if not self.client.base_url:
            out.append("set REELFORGE_F5TTS_URL for f5_tts")
        else:
            try:
                _safe_url(self.client.base_url, "/v1/synthesize", allow_local_gpu=self.client.allow_local_gpu)
            except BackendError as e:
                out.append(str(e))
        if not self.consent_recorded:
            out.append("F5-TTS voice cloning requires explicit consent_recorded=True before sending reference audio")
        if self.ref_audio is None:
            out.append("F5-TTS requires ref_audio")
        elif not self.ref_audio.is_file():
            out.append(f"missing ref_audio {self.ref_audio.name}")
        if not self.ref_text:
            out.append("F5-TTS requires ref_text matching ref_audio")
        return out

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        if self.ref_audio is None:
            raise BackendError("F5-TTS requires ref_audio")
        self.client.speak(
            text,
            out,
            ref_audio=self.ref_audio,
            ref_text=self.ref_text,
            consent_recorded=self.consent_recorded,
            speed=speed,
        )
        return out


class MMAudioFoleyAdapter:
    """MMAudio (video-to-Foley) HTTP adapter with automatic physical realism gating.

    Code is MIT, but official pretrained weights are CC BY-NC 4.0 (strictly non-commercial), so
    `rights["commercial_use"]` is hard-locked to `"forbidden"`.
    """
    name = "mmaudio"
    rights = {
        "commercial_use": "forbidden",
        "license_id": "CC-BY-NC-4.0-weights",
        "caveat": "MMAudio code is MIT, but official pretrained weights are CC BY-NC 4.0 (non-commercial)",
    }

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_MMAUDIO_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def synthesize_foley(self, video: Path, prompt: str, material: str, out: Path, *,
                         negative_prompt: str = "plastic wrapper, loud crunch, music, speech",
                         bgm_rms_dbfs: float | None = None) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_MMAUDIO_URL for mmaudio")
        url = _safe_url(self.base_url, "/v1/foley", allow_local_gpu=self.allow_local_gpu)
        raw = _post_audio(url, {
            "video_name": Path(video).name,
            "video_sha256": sha256_file(video),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "material": material,
        }, token_env="REELFORGE_MMAUDIO_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        realism = check_foley(material, stem=out, source_name=prompt, bgm_rms_dbfs=bgm_rms_dbfs)
        return {
            "provider": self.name,
            "path": str(out),
            "sha256": sha256_file(out),
            "rights": dict(self.rights),
            "realism_gate": realism,
        }


PROVIDERS.update({
    KokoroFastAPITTSAdapter.name: KokoroFastAPITTSAdapter,
    ChatterboxTTSAdapter.name: ChatterboxTTSAdapter,
    F5TTSAdapter.name: F5TTSAdapter,
})
