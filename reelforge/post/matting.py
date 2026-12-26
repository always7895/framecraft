"""Foreground subject alpha-matte adapters (M3 / v4.0.0).

Commercial-safe L1 default:
  - `SAM2BiRefNetMatteAdapter`: SAM 2 (Apache-2.0) + BiRefNet (MIT) -> L1 `commercial_use="allowed"`.

Non-commercial L3 optional:
  - `MatAnyoneMatteAdapter`: MatAnyone / MatAnyone 2 (NTU S-Lab License 1.0) -> L3 hard-locked
    `commercial_use="forbidden"`. Cannot be used in commercial builds unless the Owner explicitly
    supplies `--confirm-rights` and written `Commercial-Override:<vendor>` with an `https://` URL.

All network adapters route through `net_guard.urlopen_safe`, block local loopback under
`--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1`, reject private/metadata IPs, and land
matting outputs atomically via `.part` + `is_media()` + `verify_matte()` before `os.replace()`.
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
from reelforge.media import atomic_write_json, is_media, probe, sha256_file
from reelforge.providers import API_KEY_ENV_RX

MAX_MATTE_BYTES = 512 * 1024 * 1024  # 512 MiB safety bound


def _validate_safe_url(endpoint: str, label: str = "matting") -> tuple[str, bool]:
    """Validate matting endpoint URL against SSRF, credential injection, and --no-local-gpu."""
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


def verify_matte(video_path: Path, matte_path: Path, *, fps: int | None = None) -> dict[str, Any]:
    """Verify that a foreground alpha matte video matches source clip frame rate and covers all frames."""
    vp, mp = Path(video_path), Path(matte_path)
    if not vp.is_file() or not is_media(vp):
        raise BackendError(f"matting: source video invalid or missing: {vp.name}")
    if not mp.is_file() or not is_media(mp):
        raise BackendError(f"matting: matte video invalid or missing: {mp.name}")
    vinfo = probe(vp)
    minfo = probe(mp)
    want_fps = f"{fps}/1" if fps is not None else vinfo["fps"]
    if minfo["fps"] != want_fps:
        raise BackendError(f"matting: matte fps {minfo['fps']} does not match expected {want_fps}")
    if int(minfo["frames"]) < int(vinfo["frames"]):
        raise BackendError(f"matting: matte has {minfo['frames']} frames, fewer than clip ({vinfo['frames']})")
    return {
        "frames": int(minfo["frames"]),
        "fps": minfo["fps"],
        "width": int(minfo["width"]),
        "height": int(minfo["height"]),
        "sha256": sha256_file(mp),
    }


def _write_verified_matte(data: bytes, video_path: Path, dest: Path, *, fps: int | None = None) -> dict[str, Any]:
    """Atomically write and verify a matte video via `.part` + `verify_matte()` before `os.replace()`."""
    if not data:
        raise BackendError("matting: worker returned empty matte payload")
    if len(data) > MAX_MATTE_BYTES:
        raise BackendError(f"matting: matte payload exceeds {MAX_MATTE_BYTES} byte limit")
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or '.mp4'}")
    try:
        part.write_bytes(data)
        meta = verify_matte(video_path, part, fps=fps)
        os.replace(part, out)
        return meta
    finally:
        part.unlink(missing_ok=True)


class _HTTPMatteAdapter:
    """Base HTTP/Comfy adapter for foreground alpha-matte video generation."""

    provider_id: str = "matting"
    route_path: str = "/matte"

    def __init__(self, endpoint: str, *, api_key_env: str = "", timeout_s: float = 180.0):
        self.endpoint, self.is_loopback = _validate_safe_url(endpoint, label=self.provider_id)
        env_name = api_key_env.strip()
        if env_name and not API_KEY_ENV_RX.fullmatch(env_name):
            raise BackendError(f"{self.provider_id}: invalid api_key_env {env_name!r} (must match API key whitelist)")
        self.api_key_env = env_name
        self.timeout_s = float(timeout_s)

    def _rights(self) -> dict[str, str]:
        raise NotImplementedError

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

    def extract_matte(
        self,
        video_path: Path,
        dest: Path,
        *,
        fps: int | None = None,
        subject_prompt: str = "foreground main subject",
        extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if self.is_loopback and local_gpu_disabled():
            raise BackendError(f"{self.provider_id}: local loopback worker blocked while --no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1 is active")
        vp = Path(video_path)
        if not vp.is_file() or not is_media(vp):
            raise BackendError(f"{self.provider_id}: invalid source clip {vp.name}")
        if vp.stat().st_size > MAX_MATTE_BYTES:
            raise BackendError(f"{self.provider_id}: source clip exceeds {MAX_MATTE_BYTES} byte limit")
        payload = {
            **(extra_params or {}),
            "provider": self.provider_id,
            "subject_prompt": subject_prompt,
            "video_sha256": sha256_file(vp),
            "video_base64": base64.b64encode(vp.read_bytes()).decode("ascii"),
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
                raw = resp.read(MAX_MATTE_BYTES + 1)
                ctype = (resp.headers.get("Content-Type") or "").lower()
        except Exception as e:
            safe_msg = mask_secret(str(e), tok)
            raise BackendError(f"{self.provider_id}: matte request failed: {safe_msg}") from None
        if len(raw) > MAX_MATTE_BYTES:
            raise BackendError(f"{self.provider_id}: matte response exceeds {MAX_MATTE_BYTES} byte limit")
        if "application/json" in ctype:
            try:
                obj = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as e:
                raise BackendError(f"{self.provider_id}: invalid JSON response: {e}") from None
            if not isinstance(obj, dict):
                raise BackendError(f"{self.provider_id}: JSON response must be an object")
            b64 = obj.get("matte_base64") or obj.get("output_base64")
            if not isinstance(b64, str) or not b64:
                raise BackendError(f"{self.provider_id}: JSON response missing matte_base64")
            try:
                raw = base64.b64decode(b64, validate=True)
            except (binascii.Error, ValueError) as e:
                raise BackendError(f"{self.provider_id}: invalid base64 matte payload: {e}") from None
        meta = _write_verified_matte(raw, vp, dest, fps=fps)
        rights = self._rights()
        # Persist content-addressed provenance sidecar so Autopilot.provenance() preserves L1/L3 rights closure
        sidecar = Path(dest).with_suffix(".matte.json")
        atomic_write_json(sidecar, {
            "provider": self.provider_id,
            "sha256": meta["sha256"],
            "rights": rights,
            "status": "HOLD",
        })
        return {
            "provider": self.provider_id,
            "path": str(Path(dest)),
            "sidecar": str(sidecar),
            "rights": rights,
            "status": "HOLD",
            **meta,
        }


class SAM2BiRefNetMatteAdapter(_HTTPMatteAdapter):
    """Commercial-safe L1 default foreground alpha-matte adapter (SAM 2 Apache-2.0 + BiRefNet MIT)."""

    provider_id = "sam2_birefnet"
    route_path = "/v1/matte/sam2-birefnet"

    def _rights(self) -> dict[str, str]:
        sam = model_license("sam2")
        bi = model_license("birefnet")
        return {
            "tier": "L1",
            "commercial_use": "allowed" if (sam.commercial_use == "allowed" and bi.commercial_use == "allowed") else "unknown",
            "license_id": f"{sam.license_id}+{bi.license_id}",
            "caveat": f"{sam.note}; {bi.note}",
        }


class MatAnyoneMatteAdapter(_HTTPMatteAdapter):
    """Optional L3 MatAnyone / MatAnyone 2 adapter (NTU S-Lab 1.0, hard-locked commercial_use='forbidden')."""

    provider_id = "matanyone"
    route_path = "/v1/matte/matanyone"

    def _rights(self) -> dict[str, str]:
        lic = model_license("matanyone")
        return {
            "tier": lic.tier,
            "commercial_use": lic.commercial_use,  # strictly "forbidden"
            "license_id": lic.license_id,
            "caveat": lic.note,
        }
