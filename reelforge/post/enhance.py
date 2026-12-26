"""Stage 3.5 Per-Shot Super-Resolution & Optical-Flow VFI Enhancers (M3 / v4.0.0).

Architectural invariants:
  - Always runs PER-SHOT BEFORE `fit()` / `assemble()` and BEFORE vector caption drawing so
    optical-flow VFI NEVER interpolates across hard cuts (zero cross-cut ghosting) and vector
    typography stays razor-sharp at native output resolution.
  - Strictly conserves `target_frames` and `target_fps` via `conform()` so Timeline frame
    conservation holds 100%.
  - All built-in open-source enhancers are L1 commercial-safe:
      * `SeedVR2UpscaleAdapter` (Apache-2.0)
      * `RealESRGANUpscaleAdapter` (BSD-3-Clause)
      * `PracticalRIFEAdapter` (MIT)
  - All network calls enforce `net_guard.urlopen_safe`, block private/metadata IPs, honor
    `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1`, and land atomically via `.part` + `is_media()`.
"""
from __future__ import annotations

import base64
import binascii
import ipaddress
import json
import os
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from reelforge import net_guard
from reelforge.backends.base import BackendError
from reelforge.backends.http_job import mask_secret
from reelforge.backends.registry import local_gpu_disabled, model_license
from reelforge.media import conform, is_media, probe, sha256_file
from reelforge.providers import API_KEY_ENV_RX

MAX_ENHANCE_BYTES = 512 * 1024 * 1024  # 512 MiB safety bound


def _validate_safe_url(endpoint: str, label: str = "enhance") -> tuple[str, bool]:
    raw = endpoint.strip()
    if not raw:
        raise BackendError(f"{label}: endpoint URL is required")
    u = urllib.parse.urlsplit(raw)
    if u.username or u.password:
        raise BackendError(f"{label}: endpoint URL must not embed credentials")
    if u.query or u.fragment:
        raise BackendError(f"{label}: endpoint URL must not contain query parameters or fragments")
    host = (u.hostname or "").lower()
    if not host:
        raise BackendError(f"{label}: endpoint URL missing host")
    is_loop = net_guard.is_local_host(host)
    if u.scheme == "http":
        if not is_loop:
            raise BackendError(f"{label}: remote endpoint must use https://")
    elif u.scheme != "https":
        raise BackendError(f"{label}: unsupported URL scheme {u.scheme!r}")
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass
    else:
        try:
            net_guard.validate_ip(host.strip("[]"), allow_local=is_loop)
        except net_guard.SSRFError as e:
            raise BackendError(f"{label}: {e}") from e
    if is_loop and local_gpu_disabled():
        raise BackendError(f"{label}: local loopback worker blocked while --no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1 is active")
    return raw.rstrip("/"), is_loop


def _write_verified_video(data: bytes, dest: Path) -> Path:
    if not data:
        raise BackendError("enhance: worker returned empty video payload")
    if len(data) > MAX_ENHANCE_BYTES:
        raise BackendError(f"enhance: payload exceeds {MAX_ENHANCE_BYTES} byte limit")
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or '.mp4'}")
    try:
        part.write_bytes(data)
        if not is_media(part):
            raise BackendError(f"enhance: worker output {out.name} is not a valid media container")
        os.replace(part, out)
        return out
    finally:
        part.unlink(missing_ok=True)


class _HTTPEnhanceAdapter:
    """Base HTTP worker adapter for Stage 3.5 per-shot upscaling or frame interpolation."""

    provider_id: str = "enhance"
    model_key: str = "unknown"
    route_path: str = "/v1/enhance"

    def __init__(self, endpoint: str, *, api_key_env: str = "", timeout_s: float = 240.0):
        self.endpoint, self.is_loopback = _validate_safe_url(endpoint, label=self.provider_id)
        env_name = api_key_env.strip()
        if env_name and not API_KEY_ENV_RX.fullmatch(env_name):
            raise BackendError(f"{self.provider_id}: invalid api_key_env {env_name!r} (must match API key whitelist)")
        self.api_key_env = env_name
        self.timeout_s = float(timeout_s)

    def rights(self) -> dict[str, str]:
        lic = model_license(self.model_key)
        return {
            "tier": lic.tier,
            "commercial_use": lic.commercial_use,
            "license_id": lic.license_id,
            "caveat": lic.note,
        }

    def _token(self) -> str:
        return os.environ.get(self.api_key_env, "").strip() if self.api_key_env else ""

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/octet-stream, video/mp4, application/json"}
        tok = self._token()
        if tok:
            if self.endpoint.startswith("http://"):
                raise BackendError(f"{self.provider_id}: refusing to send bearer token over plain HTTP")
            headers["Authorization"] = f"Bearer {tok}"
        return headers

    def _post_clip(self, source: Path, dest: Path, params: dict[str, Any], *, require_same_frames: bool = False) -> dict[str, Any]:
        if self.is_loopback and local_gpu_disabled():
            raise BackendError(f"{self.provider_id}: local loopback worker blocked while --no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1 is active")
        src = Path(source)
        if not src.is_file() or not is_media(src):
            raise BackendError(f"{self.provider_id}: invalid source clip {src.name}")
        if src.stat().st_size > MAX_ENHANCE_BYTES:
            raise BackendError(f"{self.provider_id}: source clip exceeds {MAX_ENHANCE_BYTES} byte limit")
        src_info = probe(src)
        payload = {
            **params,
            "provider": self.provider_id,
            "source_sha256": sha256_file(src),
            "video_base64": base64.b64encode(src.read_bytes()).decode("ascii"),
        }
        tok = self._token()
        req = urllib.request.Request(
            f"{self.endpoint}{self.route_path}",
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        try:
            with net_guard.urlopen_safe(req, timeout=self.timeout_s) as resp:
                raw = resp.read(MAX_ENHANCE_BYTES + 1)
                ctype = (resp.headers.get("Content-Type") or "").lower()
        except Exception as e:
            safe_msg = mask_secret(str(e), tok)
            raise BackendError(f"{self.provider_id}: enhance request failed: {safe_msg}") from None
        if len(raw) > MAX_ENHANCE_BYTES:
            raise BackendError(f"{self.provider_id}: response exceeds {MAX_ENHANCE_BYTES} byte limit")
        if "application/json" in ctype:
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise BackendError(f"{self.provider_id}: invalid JSON response: {e}") from None
            if not isinstance(obj, dict):
                raise BackendError(f"{self.provider_id}: JSON response must be an object")
            b64 = obj.get("video_base64") or obj.get("output_base64")
            if not isinstance(b64, str) or not b64:
                raise BackendError(f"{self.provider_id}: JSON response missing video_base64")
            try:
                raw = base64.b64decode(b64, validate=True)
            except (binascii.Error, ValueError) as e:
                raise BackendError(f"{self.provider_id}: invalid base64 video payload: {e}") from None
        out = _write_verified_video(raw, dest)
        info = probe(out)
        if require_same_frames and int(info["frames"]) < int(src_info["frames"]):
            out.unlink(missing_ok=True)
            raise BackendError(
                f"{self.provider_id}: upscaled clip dropped frames (got {info['frames']}, source had {src_info['frames']})"
            )
        return {
            "provider": self.provider_id,
            "path": str(out),
            "sha256": sha256_file(out),
            "width": int(info["width"]),
            "height": int(info["height"]),
            "fps": info["fps"],
            "frames": int(info["frames"]),
            "rights": self.rights(),
            "status": "HOLD",
        }


class SeedVR2UpscaleAdapter(_HTTPEnhanceAdapter):
    """L1 Apache-2.0 temporal-consistent diffusion video super-resolution adapter."""

    provider_id = "seedvr2"
    model_key = "seedvr2"
    route_path = "/v1/upscale/seedvr2"

    def upscale(self, source: Path, dest: Path, *, scale: int = 2) -> dict[str, Any]:
        if scale not in (1, 2, 4):
            raise ValueError(f"seedvr2: unsupported scale {scale!r}, choose 1, 2 or 4")
        return self._post_clip(source, dest, {"scale": scale}, require_same_frames=True)


class RealESRGANUpscaleAdapter(_HTTPEnhanceAdapter):
    """L1 BSD-3-Clause fast per-frame super-resolution adapter."""

    provider_id = "realesrgan"
    model_key = "realesrgan"
    route_path = "/v1/upscale/realesrgan"

    def upscale(self, source: Path, dest: Path, *, scale: int = 2) -> dict[str, Any]:
        if scale not in (1, 2, 4):
            raise ValueError(f"realesrgan: unsupported scale {scale!r}, choose 1, 2 or 4")
        return self._post_clip(source, dest, {"scale": scale}, require_same_frames=True)


class PracticalRIFEAdapter(_HTTPEnhanceAdapter):
    """L1 MIT per-shot optical-flow frame interpolation adapter (runs strictly inside shot boundaries)."""

    provider_id = "practical_rife"
    model_key = "practical_rife"
    route_path = "/v1/vfi/practical-rife"

    def interpolate(self, source: Path, dest: Path, *, target_fps: int) -> dict[str, Any]:
        if not (24 <= target_fps <= 60):
            raise ValueError(f"practical_rife: target_fps must be within [24, 60], got {target_fps}")
        return self._post_clip(source, dest, {"target_fps": target_fps})


def enhance_shot_clip(
    source: Path,
    dest: Path,
    *,
    target_width: int,
    target_height: int,
    target_fps: int,
    target_frames: int,
    scale: int = 1,
    vfi_fps: int | None = None,
    upscale_adapter: SeedVR2UpscaleAdapter | RealESRGANUpscaleAdapter | None = None,
    vfi_adapter: PracticalRIFEAdapter | None = None,
) -> dict[str, Any]:
    """Run Stage 3.5 per-shot upscale and/or VFI, then strictly conform to (width, height, fps, frames).

    Executes strictly on an isolated single-shot clip BEFORE caption drawing so:
      1. Zero cross-cut optical-flow ghosting can occur.
      2. Final frame count is strictly conserved (`probe(dest)['frames'] == target_frames`).
    """
    if scale not in (1, 2, 4):
        raise ValueError(f"enhance_shot_clip: unsupported scale {scale!r}, choose 1, 2 or 4")
    if target_frames < 1:
        raise ValueError(f"enhance_shot_clip: target_frames must be >= 1, got {target_frames}")
    src = Path(source)
    out = Path(dest)
    if not src.is_file() or not is_media(src):
        raise BackendError(f"enhance_shot_clip: invalid source {src.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    current = src
    steps: list[dict[str, Any]] = []
    temps: list[Path] = []
    try:
        if upscale_adapter is not None and scale > 1:
            up_tmp = out.with_name(f"{out.stem}.up.{uuid.uuid4().hex[:6]}.mp4")
            temps.append(up_tmp)
            steps.append(upscale_adapter.upscale(current, up_tmp, scale=scale))
            current = up_tmp
        if vfi_adapter is not None and vfi_fps is not None:
            vfi_tmp = out.with_name(f"{out.stem}.vfi.{uuid.uuid4().hex[:6]}.mp4")
            temps.append(vfi_tmp)
            steps.append(vfi_adapter.interpolate(current, vfi_tmp, target_fps=vfi_fps))
            current = vfi_tmp
        # Strict frame conservation + exact target geometry/fps
        part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or '.mp4'}")
        temps.append(part)
        conform(current, part, target_width, target_height, target_fps, target_frames, in_s=0.0, hold=True)
        info = probe(part)
        if int(info["frames"]) != target_frames or info["fps"] != f"{target_fps}/1":
            raise BackendError(
                f"enhance_shot_clip: frame conservation broken (got {info['frames']}f @ {info['fps']}, "
                f"expected {target_frames}f @ {target_fps}/1)"
            )
        os.replace(part, out)
        return {
            "path": str(out),
            "sha256": sha256_file(out),
            "width": int(info["width"]),
            "height": int(info["height"]),
            "fps": info["fps"],
            "frames": int(info["frames"]),
            "steps": steps,
            "status": "HOLD",
        }
    finally:
        for t in temps:
            t.unlink(missing_ok=True)
