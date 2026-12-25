"""Pluggable open-source TTS and video-to-Foley HTTP adapters (Kokoro-FastAPI, Chatterbox, F5-TTS, MMAudio).

Zero added runtime dependencies (stdlib urllib + wave). Enforces:
  - HTTPS or loopback (127.0.0.1 / localhost / ::1) endpoints only; redirects blocked.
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

from framecraft.backends.base import BackendError
from framecraft.media import sha256_file
from framecraft.net_guard import NoRedirect as _NoRedirect
from framecraft.net_guard import SafeHTTPHandler, SafeHTTPSHandler
from framecraft.qa.audio_realism_gate import check_foley

MAX_AUDIO_BYTES = 128 * 1024 * 1024  # 128 MB safety cap
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open


def _safe_url(base_url: str, path: str) -> str:
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    u = urllib.parse.urlsplit(url)
    if u.scheme == "https":
        return url
    if u.scheme == "http" and (u.hostname or "").lower() in _LOCAL_HOSTS:
        return url
    raise BackendError(f"refused insecure non-local endpoint {u.scheme}://{u.netloc}; use https:// or localhost")


def _post_audio(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 120.0) -> bytes:
    headers = {"Content-Type": "application/json", "Accept": "audio/wav, application/octet-stream"}
    if token_env and (tok := os.environ.get(token_env, "").strip()):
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
    rights = {"commercial_use": "unknown", "license_note": "check Kokoro model & voice pack licence"}

    def __init__(self, base_url: str | None = None, *, default_voice: str = "af_heart"):
        self.base_url = (base_url or os.environ.get("FRAMECRAFT_KOKORO_API_URL", "")).strip()
        self.default_voice = default_voice

    def speak(self, text: str, out: Path, voice: str = "", speed: float = 1.0) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set FRAMECRAFT_KOKORO_API_URL for kokoro_fastapi")
        url = _safe_url(self.base_url, "/v1/audio/speech")
        raw = _post_audio(url, {
            "model": "kokoro",
            "input": text,
            "voice": voice or self.default_voice,
            "speed": float(speed),
            "response_format": "wav",
        }, token_env="FRAMECRAFT_KOKORO_API_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {"provider": self.name, "path": str(out), "sha256": sha256_file(out), "rights": dict(self.rights)}


class ChatterboxTTSProvider:
    """Chatterbox open-source expressive TTS HTTP adapter (Resemble AI MIT)."""
    name = "chatterbox"
    rights = {"commercial_use": "unknown", "license_note": "Chatterbox code is MIT; verify voice reference consent"}

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("FRAMECRAFT_CHATTERBOX_URL", "")).strip()

    def speak(self, text: str, out: Path, voice: str = "", speed: float = 1.0, *, exaggeration: float = 0.5,
              ref_audio: Path | None = None, consent_recorded: bool = False) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set FRAMECRAFT_CHATTERBOX_URL for chatterbox")
        if ref_audio is not None and not consent_recorded:
            raise BackendError("voice cloning requires explicit consent_recorded=True")
        payload: dict[str, Any] = {"text": text, "voice": voice, "speed": float(speed), "exaggeration": float(exaggeration)}
        if ref_audio is not None:
            payload["ref_audio_b64"] = base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii")
        url = _safe_url(self.base_url, "/v1/tts")
        raw = _post_audio(url, payload, token_env="FRAMECRAFT_CHATTERBOX_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {"provider": self.name, "path": str(out), "sha256": sha256_file(out), "rights": dict(self.rights)}


class F5TTSProvider:
    """F5-TTS zero-shot multilingual (Mandarin + English) HTTP adapter."""
    name = "f5_tts"
    rights = {"commercial_use": "unknown", "license_note": "check F5-TTS weights licence (CC-BY-NC for some checkpoints) and speaker consent"}

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("FRAMECRAFT_F5TTS_URL", "")).strip()

    def speak(self, text: str, out: Path, *, ref_audio: Path, ref_text: str, consent_recorded: bool = False, speed: float = 1.0) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set FRAMECRAFT_F5TTS_URL for f5_tts")
        if not consent_recorded:
            raise BackendError("F5-TTS voice cloning requires explicit consent_recorded=True before sending reference audio")
        if not ref_text.strip():
            raise BackendError("F5-TTS requires ref_text matching ref_audio")
        url = _safe_url(self.base_url, "/v1/synthesize")
        raw = _post_audio(url, {
            "gen_text": text,
            "ref_text": ref_text,
            "ref_audio_b64": base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii"),
            "speed": float(speed),
        }, token_env="FRAMECRAFT_F5TTS_KEY")
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {"provider": self.name, "path": str(out), "sha256": sha256_file(out), "rights": dict(self.rights)}


class MMAudioFoleyAdapter:
    """MMAudio (video-to-Foley) HTTP adapter with automatic physical realism gating."""
    name = "mmaudio"
    rights = {"commercial_use": "unknown", "license_note": "verify MMAudio model weights licence before commercial use"}

    def __init__(self, base_url: str | None = None):
        self.base_url = (base_url or os.environ.get("FRAMECRAFT_MMAUDIO_URL", "")).strip()

    def synthesize_foley(self, video: Path, prompt: str, material: str, out: Path, *,
                         negative_prompt: str = "plastic wrapper, loud crunch, music, speech",
                         bgm_rms_dbfs: float | None = None) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set FRAMECRAFT_MMAUDIO_URL for mmaudio")
        url = _safe_url(self.base_url, "/v1/foley")
        raw = _post_audio(url, {
            "video_name": Path(video).name,
            "video_sha256": sha256_file(video),
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "material": material,
        }, token_env="FRAMECRAFT_MMAUDIO_KEY")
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
