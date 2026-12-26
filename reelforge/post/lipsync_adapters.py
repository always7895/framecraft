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
import os
from pathlib import Path
from typing import Any, Literal

from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import liveportrait_license, model_license
from reelforge.media import sha256_file
from reelforge.qa import lip_sync_gate

MAX_VIDEO_BYTES = 512 * 1024 * 1024  # 512 MB cap
DetectorKind = Literal["yunet", "mediapipe", "insightface"]


def _safe_lipsync_url(base_url: str, path: str, *, allow_local_gpu: bool = False) -> str:
    url, _ = validate_service_url(base_url, path, label="lipsync adapter", allow_local_gpu=allow_local_gpu)
    return url


def _post_video(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 600.0) -> bytes:
    return post_media_json(
        url, payload, label="lipsync service", accept="video/mp4, application/octet-stream",
        token_env=token_env, timeout=timeout, max_bytes=MAX_VIDEO_BYTES,
    )


class _BaseLipSyncAdapter:
    name: str = ""
    env_url: str = ""
    env_key: str = ""
    endpoint_path: str = "/v1/lipsync"

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def _rights(self, detector: DetectorKind = "yunet") -> dict[str, str]:
        if detector == "insightface" or self.name == "liveportrait":
            lic = liveportrait_license(detector)
        else:
            lic = model_license(self.name)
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
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_VIDEO_BYTES, default_suffix=".mp4")
        qa = lip_sync_gate.run_gate(dest, max_lag_ms=max_lag_ms) if run_qa else {"verdict": "SKIPPED"}
        return {
            "provider": self.name,
            "detector": detector,
            "path": str(dest),
            "sha256": sha256_file(dest),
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
