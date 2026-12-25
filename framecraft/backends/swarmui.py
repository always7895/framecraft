"""SwarmUI HTTP API backend (images and video). Reads FRAMECRAFT_SWARMUI_URL and optional FRAMECRAFT_SWARMUI_TOKEN.

Workflow:
  1. POST /API/GetNewSession -> session_id
  2. POST /API/GenerateText2Image or /API/GenerateVideo with session_id + job parameters

All outbound HTTP requests go through `framecraft.net_guard` (SSRF, metadata IP, DNS rebinding, and redirect defense).
Respects `FRAMECRAFT_DISABLE_LOCAL_GPU=1` / `--no-local-gpu`: when `FRAMECRAFT_SWARMUI_URL` resolves to a local loopback
address while local GPU is disabled, the backend reports unavailable and refuses submission, while remote HTTPS SwarmUI
servers remain usable.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from framecraft.net_guard import build_safe_opener, is_local

from .base import BackendError, JobSpec, RenderBackend, RenderResult
from .registry import local_gpu_disabled

MAX_RESPONSE_BYTES = 128 * 1024 * 1024


def _mask(text: str, token: str | None) -> str:
    if token:
        text = text.replace(token, "***")
    return " ".join(text.split())[:500]


class SwarmUIBackend(RenderBackend):
    name = "swarmui"
    kinds = frozenset({"image", "video"})

    def __init__(
        self,
        out_dir: Path,
        url: str | None = None,
        token: str | None = None,
        *,
        allow_local_gpu: bool = False,
        timeout_s: float = 1800.0,
        opener: Callable[..., Any] | None = None,
    ):
        self.out_dir = Path(out_dir)
        self.url = (url if url is not None else os.environ.get("FRAMECRAFT_SWARMUI_URL", "")).strip().rstrip("/")
        self._token = token if token is not None else os.environ.get("FRAMECRAFT_SWARMUI_TOKEN") or None
        self.allow_local_gpu = bool(allow_local_gpu)
        self.timeout_s = float(timeout_s)
        self._open = opener or build_safe_opener().open
        if self.url and is_local(self.url) and token is None:
            # Never forward a remote token when falling back to a local loopback endpoint
            self._token = None

    def availability(self) -> tuple[bool, str]:
        """Return (is_available, reason) without making network requests."""
        if not self.url:
            return False, "FRAMECRAFT_SWARMUI_URL is not set; configure a SwarmUI server URL"
        local = is_local(self.url)
        if local and local_gpu_disabled() and not self.allow_local_gpu:
            return False, "SwarmUI points to a local address while local GPU is disabled (FRAMECRAFT_DISABLE_LOCAL_GPU / --no-local-gpu)"
        if not local and not self.url.startswith("https://"):
            return False, "a remote SwarmUI URL must use https"
        return True, "ready"

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        if not job.prompt.strip():
            out.append("prompt is empty")
        p = job.params
        if (steps := p.get("steps")) is not None and (not isinstance(steps, int) or not 1 <= steps <= 200):
            out.append("params.steps must be an integer between 1 and 200")
        if (cfg := p.get("cfgscale")) is not None and (not isinstance(cfg, (int, float)) or not 0 <= float(cfg) <= 30):
            out.append("params.cfgscale must be between 0 and 30")
        return out

    def _endpoint(self, job: JobSpec) -> str:
        return "/API/GenerateVideo" if job.kind == "video" else "/API/GenerateText2Image"

    def workflow(self, job: JobSpec) -> dict[str, Any]:
        p = job.params
        payload: dict[str, Any] = {
            "prompt": job.prompt,
            "negativeprompt": job.negative_prompt,
            "width": job.width,
            "height": job.height,
            "seed": job.seed,
            "steps": p.get("steps", 20),
            "cfgscale": p.get("cfgscale", 7.0),
            "images": 1,
        }
        if model := p.get("model"):
            payload["model"] = str(model)
        if job.kind == "video":
            payload["frames"] = job.num_frames
            payload["fps"] = job.fps
            if video_model := p.get("video_model"):
                payload["video_model"] = str(video_model)
        if isinstance(extra := p.get("extra"), dict):
            for k, v in extra.items():
                if k != "session_id":
                    payload[k] = v
        return payload

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        ok, reason = self.availability()
        return RenderResult(
            job_id=job.id,
            backend=self.name,
            status="planned",
            metadata={
                "endpoint": self._endpoint(job),
                "payload": self.workflow(job),
                "available": ok,
                "reason": reason,
            },
        )

    def _headers(self, include_auth: bool = True, content_type: str | None = None) -> dict[str, str]:
        h: dict[str, str] = {"Accept": "application/json"}
        if content_type:
            h["Content-Type"] = content_type
        if include_auth and self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _call(self, path: str, body: dict[str, Any] | None = None) -> bytes:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.url + path,
            data=data,
            headers=self._headers(include_auth=True, content_type="application/json" if data is not None else None),
            method="POST" if data is not None else "GET",
        )
        try:
            with self._open(req, timeout=min(self.timeout_s, 300.0)) as r:
                raw = r.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise BackendError(f"SwarmUI {path} response exceeded {MAX_RESPONSE_BYTES >> 20} MB limit")
                return raw
        except urllib.error.HTTPError as e:
            try:
                said = e.read(1000).decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                said = ""
            raise BackendError(f"SwarmUI {path} returned HTTP {e.code}: {_mask(said, self._token)}") from None
        except (OSError, http.client.HTTPException) as e:
            raise BackendError(f"SwarmUI {path} unreachable: {_mask(str(e), self._token)}") from None

    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        raw = self._call(path, body)
        try:
            obj = json.loads(raw)
        except ValueError:
            raise BackendError(f"SwarmUI {path} returned invalid JSON") from None
        if not isinstance(obj, dict):
            raise BackendError(f"SwarmUI {path} returned a non-object JSON payload")
        if err := obj.get("error"):
            raise BackendError(f"SwarmUI {path} error: {_mask(str(err), self._token)}")
        return obj

    def _get_session_id(self) -> str:
        res = self._post_json("/API/GetNewSession", {})
        sid = res.get("session_id")
        if not isinstance(sid, str) or not sid.strip():
            raise BackendError("SwarmUI /API/GetNewSession did not return a valid session_id")
        return sid.strip()

    def _fetch_artifact(self, ref: str) -> bytes:
        if ref.startswith("data:"):
            head, sep, b64 = ref.partition(",")
            if not sep or ";base64" not in head:
                raise BackendError("SwarmUI returned unsupported data URI")
            try:
                return base64.b64decode(b64, validate=True)
            except ValueError:
                raise BackendError("SwarmUI returned invalid base64 artifact") from None
        parsed = urllib.parse.urlsplit(ref)
        if parsed.scheme:
            # Refuse downloading from any other origin so credentials or SSRF cannot leak
            base = urllib.parse.urlsplit(self.url)
            if (parsed.scheme, parsed.netloc) != (base.scheme, base.netloc):
                raise BackendError("SwarmUI returned an artifact URL on a different host; refused")
            path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        else:
            path = "/" + ref.lstrip("/")
        return self._call(path, body=None)

    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        ok, reason = self.availability()
        if not ok:
            raise BackendError(reason)
        session_id = self._get_session_id()
        endpoint = self._endpoint(job)
        payload = {**self.workflow(job), "session_id": session_id}
        res = self._post_json(endpoint, payload)
        items = res.get("videos") or res.get("images") or ([res["video"]] if isinstance(res.get("video"), str) else None)
        if not isinstance(items, list) or not items or not isinstance(items[0], str):
            raise BackendError(f"SwarmUI {endpoint} returned no output media")
        raw = self._fetch_artifact(items[0])
        if not raw:
            raise BackendError(f"SwarmUI {endpoint} returned an empty media payload")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".mp4" if job.kind == "video" else ".png"
        out = self.out_dir / f"{job.id}{ext}"
        part = out.with_name(f"{out.name}.part")
        try:
            part.write_bytes(raw)
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
        return RenderResult(
            job_id=job.id,
            backend=self.name,
            status="succeeded",
            outputs=(out,),
            metadata={"endpoint": endpoint, "session_id": session_id},
        )
