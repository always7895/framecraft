"""Audio-driven talking-head & lip-sync HTTP adapters (EchoMimic, InfiniteTalk, LivePortrait+YuNet).

Hard Safety & Licensing Contract:
  1. Biometric Consent Hard Gate: EVERY adapter refuses to run unless `consent_recorded=True` is explicitly passed,
     regardless of whether `intended_use` is commercial or noncommercial.
  2. License Safety:
     - EchoMimic (Apache-2.0) and InfiniteTalk (Apache-2.0) are L1 Commercial-Safe.
     - LivePortrait (MIT) is L1 Commercial-Safe ONLY when locked to `detector="yunet"` or `"mediapipe"`;
       `detector="insightface"` is hard-locked L3 `commercial_use: "forbidden"`.
  3. All network traffic goes through `net_guard` and respects `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1`.
  4. Automatically evaluates generated output via `reelforge.qa.lip_sync_gate.run_gate()`.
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
from reelforge.backends.registry import liveportrait_license, local_gpu_disabled, model_license
from reelforge.media import sha256_file
from reelforge.net_guard import is_local, is_local_host, safe_opener
from reelforge.qa import lip_sync_gate

MAX_VIDEO_BYTES = 512 * 1024 * 1024  # 512 MB cap
_open = safe_opener().open
DetectorKind = Literal["yunet", "mediapipe", "insightface"]


def _safe_lipsync_url(base_url: str, path: str, *, allow_local_gpu: bool = False) -> str:
    url = base_url.rstrip("/") + "/" + path.lstrip("/")
    u = urllib.parse.urlsplit(url)
    host = (u.hostname or "").lower()
    local = is_local(url) or is_local_host(host)
    if local:
        if u.scheme not in ("http", "https"):
            raise BackendError(f"lipsync adapter: unsupported scheme {u.scheme}://{u.netloc}")
        if local_gpu_disabled() and not allow_local_gpu:
            raise BackendError(
                f"blocked local loopback lipsync endpoint {u.scheme}://{u.netloc} while local GPU is disabled "
                "(--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)"
            )
        if u.scheme == "http" and not is_local_host(host):
            raise BackendError(f"lipsync adapter: plain http only allowed on explicit loopback, got {u.netloc}")
        return url
    if u.scheme == "https":
        return url
    raise BackendError(f"lipsync adapter: non-local endpoint must use https://, got {u.scheme}://{u.netloc}")


def _post_video(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 600.0) -> bytes:
    headers = {"Content-Type": "application/json", "Accept": "video/mp4, application/octet-stream"}
    if token_env and url.startswith("https://") and (tok := os.environ.get(token_env, "").strip()):
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers, method="POST")
    try:
        with _open(req, timeout=timeout) as r:
            raw = r.read(MAX_VIDEO_BYTES + 1)
    except urllib.error.HTTPError as e:
        raise BackendError(f"lipsync service HTTP {e.code}") from None
    except urllib.error.URLError as e:
        raise BackendError(f"lipsync service unreachable: {e.reason}") from None
    if len(raw) > MAX_VIDEO_BYTES:
        raise BackendError("lipsync response exceeded 512 MB safety cap")
    if not raw:
        raise BackendError("lipsync service returned empty bytes")
    return raw


class _BaseLipSyncAdapter:
    name: str = ""
    env_url: str = ""
    env_key: str = ""
    endpoint_path: str = "/v1/lipsync"

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def _rights(self, detector: DetectorKind = "yunet") -> dict[str, str]:
        lic = liveportrait_license(detector) if self.name == "liveportrait" else model_license(self.name)
        return {
            "commercial_use": lic.commercial_use,
            "license_id": lic.license_id,
            "caveat": f"{lic.note}; likeness_and_voice_consent_recorded",
        }

    def animate(
        self,
        face_or_video: Path,
        audio: Path,
        out: Path,
        *,
        consent_recorded: bool = False,
        detector: DetectorKind = "yunet",
        fps: int = 24,
        max_lag_ms: float = 45.0,
        run_qa: bool = True,
    ) -> dict[str, Any]:
        if not consent_recorded:
            raise BackendError(
                f"{self.name}: face/likeness lip-sync requires explicit consent_recorded=True (applies to commercial and noncommercial)"
            )
        if not self.base_url:
            raise BackendError(f"set {self.env_url} for {self.name}")
        face_p, audio_p = Path(face_or_video), Path(audio)
        if not face_p.is_file():
            raise FileNotFoundError(f"missing face/source media {face_p.name}")
        if not audio_p.is_file():
            raise FileNotFoundError(f"missing driving audio {audio_p.name}")

        url = _safe_lipsync_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)
        raw = _post_video(
            url,
            {
                "model": self.name,
                "detector": detector,
                "fps": int(fps),
                "face_name": face_p.name,
                "face_b64": base64.b64encode(face_p.read_bytes()).decode("ascii"),
                "audio_name": audio_p.name,
                "audio_b64": base64.b64encode(audio_p.read_bytes()).decode("ascii"),
            },
            token_env=self.env_key,
        )
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(raw)
        qa = lip_sync_gate.run_gate(out, max_lag_ms=max_lag_ms) if run_qa else {"verdict": "SKIPPED"}
        return {
            "provider": self.name,
            "detector": detector,
            "path": str(out),
            "sha256": sha256_file(out),
            "consent_recorded": True,
            "rights": self._rights(detector),
            "lip_sync_gate": qa,
        }


class EchoMimicAdapter(_BaseLipSyncAdapter):
    name = "echomimic"
    env_url = "REELFORGE_ECHOMIMIC_URL"
    env_key = "REELFORGE_ECHOMIMIC_KEY"


class InfiniteTalkAdapter(_BaseLipSyncAdapter):
    name = "infinitetalk"
    env_url = "REELFORGE_INFINITETALK_URL"
    env_key = "REELFORGE_INFINITETALK_KEY"


class LivePortraitAdapter(_BaseLipSyncAdapter):
    name = "liveportrait"
    env_url = "REELFORGE_LIVEPORTRAIT_URL"
    env_key = "REELFORGE_LIVEPORTRAIT_KEY"
