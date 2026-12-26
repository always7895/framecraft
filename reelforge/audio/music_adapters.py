"""AI Music generation adapters (ACE-Step 1.5, DiffRhythm 2), ToS-safe Suno/Udio local ingest, and Demucs stem separation.

Zero added runtime dependencies (stdlib urllib + wave).
Strict license & ToS guarantees:
  - ACE-Step 1.5 (MIT) and DiffRhythm 2 (Apache-2.0) are L1 Commercial-Safe (`commercial_use: "allowed"`).
  - Suno and Udio have ZERO web scraping, ZERO cookie theft, and ZERO CAPTCHA bypass: users export their own tracks
    locally and pass them to `ingest_music_export()`, which hashes the file, runs `beatsync.find_beats()`, prepares a
    loop-safe 40ms-faded bed, and stamps L3 `commercial_use: "forbidden"` for `basic_free`/`unknown` (or L2 `unknown`
    for declared `pro`/`premier`).
  - Demucs (`htdemucs`) is L2 Conditional (`commercial_use: "unknown"`, `MUSDB18-HQ` dataset caveat).
  - All HTTP endpoints route through `net_guard` and honor `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1`.
"""
from __future__ import annotations

import base64
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Literal

from reelforge.backends.base import BackendError
from reelforge.backends.registry import local_gpu_disabled, model_license
from reelforge.clip.beatsync import find_beats
from reelforge.media import audio_seconds, is_media, sha256_file
from reelforge.net_guard import is_local, is_local_host, safe_opener
from reelforge.post.audio_master import prepare_bed

MAX_MUSIC_BYTES = 256 * 1024 * 1024  # 256 MB cap
_open = safe_opener().open
LicenseTier = Literal["unknown", "basic_free", "pro", "premier"]


def _safe_music_url(base_url: str, path: str, *, allow_local_gpu: bool = False) -> str:
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    local = is_local(url) or is_local_host(host)
    if local:
        if u.scheme not in ("http", "https"):
            raise BackendError(f"music adapter: unsupported scheme {u.scheme}://{u.netloc}")
        if local_gpu_disabled() and not allow_local_gpu:
            raise BackendError(
                f"blocked local loopback music endpoint {u.scheme}://{u.netloc} while local GPU is disabled "
                "(--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)"
            )
        if u.scheme == "http" and not is_local_host(host):
            raise BackendError(f"music adapter: plain http only allowed on explicit loopback, got {u.netloc}")
        return url
    if u.scheme == "https":
        return url
    raise BackendError(f"music adapter: non-local endpoint must use https://, got {u.scheme}://{u.netloc}")


def _post_music(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 300.0) -> bytes:
    headers = {"Content-Type": "application/json", "Accept": "audio/wav, application/octet-stream, application/json"}
    if token_env and url.startswith("https://") and (tok := os.environ.get(token_env, "").strip()):
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers, method="POST")
    try:
        with _open(req, timeout=timeout) as r:
            raw = r.read(MAX_MUSIC_BYTES + 1)
    except urllib.error.HTTPError as e:
        raise BackendError(f"music service HTTP {e.code}") from None
    except urllib.error.URLError as e:
        raise BackendError(f"music service unreachable: {e.reason}") from None
    if len(raw) > MAX_MUSIC_BYTES:
        raise BackendError("music response exceeded 256 MB safety cap")
    if not raw:
        raise BackendError("music service returned empty audio")
    return raw


class ACEStepMusicAdapter:
    """ACE-Step 1.5 open-source music generation HTTP adapter (MIT, L1 Commercial-Safe)."""
    name = "ace_step_1_5"
    rights = {
        "commercial_use": model_license("ace_step_1_5").commercial_use,
        "license_id": model_license("ace_step_1_5").license_id,
        "caveat": "ACE-Step 1.5 MIT open-source weights",
    }

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_ACESTEP_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def generate(
        self,
        prompt: str,
        out: Path,
        *,
        seconds: float = 24.0,
        lyrics: str = "",
        instrumental: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_ACESTEP_URL for ace_step_1_5")
        if not prompt.strip():
            raise ValueError("music prompt cannot be empty")
        if not (4.0 <= seconds <= 600.0):
            raise ValueError("seconds must be between 4 and 600")
        url = _safe_music_url(self.base_url, "/v1/music/generate", allow_local_gpu=self.allow_local_gpu)
        raw = _post_music(
            url,
            {
                "model": "ace-step-1.5",
                "prompt": prompt.strip(),
                "lyrics": "" if instrumental else lyrics,
                "instrumental": bool(instrumental),
                "duration_s": float(seconds),
                "seed": int(seed),
                "format": "wav",
            },
            token_env="REELFORGE_ACESTEP_KEY",
        )
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {
            "provider": self.name,
            "path": str(out),
            "sha256": sha256_file(out),
            "seconds": round(audio_seconds(out), 3) if is_media(out) else float(seconds),
            "rights": dict(self.rights),
        }


class DiffRhythmMusicAdapter:
    """DiffRhythm 2 open-source music generation HTTP adapter (Apache-2.0, L1 Commercial-Safe)."""
    name = "diffrhythm_2"
    rights = {
        "commercial_use": model_license("diffrhythm_2").commercial_use,
        "license_id": model_license("diffrhythm_2").license_id,
        "caveat": "DiffRhythm 2 Apache-2.0 open-source weights",
    }

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_DIFFRHYTHM_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def generate(
        self,
        prompt: str,
        out: Path,
        *,
        seconds: float = 24.0,
        lyrics: str = "",
        instrumental: bool = True,
        seed: int = 42,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_DIFFRHYTHM_URL for diffrhythm_2")
        if not prompt.strip():
            raise ValueError("music prompt cannot be empty")
        if not (4.0 <= seconds <= 285.0):
            raise ValueError("seconds must be between 4 and 285")
        url = _safe_music_url(self.base_url, "/v1/music/generate", allow_local_gpu=self.allow_local_gpu)
        raw = _post_music(
            url,
            {
                "model": "diffrhythm-2",
                "style_prompt": prompt.strip(),
                "lyrics": "" if instrumental else lyrics,
                "instrumental": bool(instrumental),
                "duration_s": float(seconds),
                "seed": int(seed),
                "format": "wav",
            },
            token_env="REELFORGE_DIFFRHYTHM_KEY",
        )
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        return {
            "provider": self.name,
            "path": str(out),
            "sha256": sha256_file(out),
            "seconds": round(audio_seconds(out), 3) if is_media(out) else float(seconds),
            "rights": dict(self.rights),
        }


class DemucsStemAdapter:
    """Demucs vocal/instrumental stem separation HTTP adapter (L2 Conditional: MUSDB18-HQ weights caveat)."""
    name = "demucs_htdemucs"
    rights = {
        "commercial_use": model_license("demucs_htdemucs").commercial_use,
        "license_id": model_license("demucs_htdemucs").license_id,
        "caveat": model_license("demucs_htdemucs").note,
    }

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_DEMUCS_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def separate(self, source_audio: Path, out_dir: Path, *, stem: Literal["no_vocals", "vocals"] = "no_vocals") -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_DEMUCS_URL for demucs_htdemucs")
        src = Path(source_audio)
        if not src.is_file():
            raise FileNotFoundError(f"missing source audio {src.name}")
        url = _safe_music_url(self.base_url, "/v1/stems/separate", allow_local_gpu=self.allow_local_gpu)
        raw = _post_music(
            url,
            {
                "model": "htdemucs",
                "stem": stem,
                "filename": src.name,
                "audio_b64": base64.b64encode(src.read_bytes()).decode("ascii"),
            },
            token_env="REELFORGE_DEMUCS_KEY",
        )
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{src.stem}.{stem}.wav"
        out_path.write_bytes(raw)
        return {
            "provider": self.name,
            "stem": stem,
            "path": str(out_path),
            "sha256": sha256_file(out_path),
            "rights": dict(self.rights),
        }


def ingest_music_export(
    source_path: Path | str,
    out_wav: Path | str,
    *,
    platform: Literal["suno_ingest", "udio_ingest"] = "suno_ingest",
    license_tier: LicenseTier = "unknown",
    total_s: float | None = None,
    loop: bool = False,
    seamless_loop: bool = False,
    fade_out_s: float = 0.6,
) -> dict[str, Any]:
    """ToS-safe ingest of a user's locally exported Suno or Udio audio file (ZERO web scraping or cookie access).

    Verifies media container, locks SHA-256, extracts beat & drop timestamps via `beatsync.find_beats()`,
    prepares a clean 48 kHz stereo bed with 40ms crossfade/fade-out, and enforces strict commercial licensing:
      - `basic_free` or `unknown` -> L3 `commercial_use: "forbidden"`
      - `pro` or `premier`        -> L2 `commercial_use: "unknown"` (Owner must declare subscription proof in Brief.assets)
    """
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"missing exported music file: {src.name}")
    if not is_media(src):
        raise ValueError(f"{src.name} is not a recognized audio/media file")

    src_sha = sha256_file(src)
    src_dur = audio_seconds(src)
    target_s = float(total_s) if total_s is not None else max(0.5, src_dur)
    bed_path = prepare_bed(src, out_wav, total_s=target_s, loop=loop, fade_out_s=fade_out_s, seamless_loop=seamless_loop)
    beats_info = find_beats(bed_path)

    lic = model_license("suno_pro" if license_tier in ("pro", "premier") else "suno_free")
    return {
        "provider": platform,
        "source_name": src.name,
        "source_sha256": src_sha,
        "bed_path": str(bed_path),
        "bed_sha256": sha256_file(bed_path),
        "duration_s": round(target_s, 3),
        "license_tier": license_tier,
        "rights": {
            "commercial_use": lic.commercial_use,
            "license_id": lic.license_id if platform == "suno_ingest" else f"Udio-{license_tier}",
            "caveat": lic.note,
        },
        "beats": beats_info,
    }
