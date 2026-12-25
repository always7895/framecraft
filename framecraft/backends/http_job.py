"""Generic async cloud HTTP Submit+Poll backend (Modal, Replicate, fal, RunPod, or custom endpoints).

Configuration via constructor arguments or environment variables:
  - FRAMECRAFT_HTTP_JOB_SUBMIT_URL   (e.g. https://api.example.com/v1/jobs)
  - FRAMECRAFT_HTTP_JOB_STATUS_URL   (template containing {job_id}, e.g. https://api.example.com/v1/jobs/{job_id})
  - FRAMECRAFT_HTTP_JOB_API_KEY_ENV  (name of env var holding API token; default FRAMECRAFT_HTTP_JOB_API_KEY)
  - FRAMECRAFT_HTTP_JOB_AUTH_SCHEME  (Authorization prefix, e.g. Bearer, Token, Key; default Bearer)
  - FRAMECRAFT_HTTP_JOB_COST_USD     (estimated USD cost per job; default 0.25)

Hard safety locks:
  1. Mandatory `--max-usd` budget lock: defaults to 0.0 USD. Any submit whose estimated cost exceeds `max_usd`
     raises `BudgetLimitError` before touching the network.
  2. `dry_run=True` returns a structured cost/request estimate report without touching the network.
  3. All network traffic routes through `framecraft.net_guard` (SSRF, metadata IP, DNS rebinding, no redirects).
  4. API tokens are read strictly from environment variables and masked in every error message and log.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from framecraft.net_guard import build_safe_opener, is_local

from .base import BackendError, JobSpec, RenderBackend, RenderResult
from .registry import local_gpu_disabled

DEFAULT_API_KEY_ENV = "FRAMECRAFT_HTTP_JOB_API_KEY"
DEFAULT_COST_USD = Decimal("0.25")
ENV_NAME_RX = re.compile(r"^[A-Z][A-Z0-9_]{1,63}$")
MAX_RESPONSE_BYTES = 256 * 1024 * 1024


class BudgetLimitError(BackendError):
    """Raised when estimated job cost exceeds the configured --max-usd budget lock."""


def _to_usd(value: Any, *, field: str = "usd") -> Decimal:
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a non-negative USD amount, got {value!r}") from None
    if not dec.is_finite() or dec < 0:
        raise ValueError(f"{field} must be a non-negative USD amount, got {value!r}")
    return dec


def mask_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of the API token and strip Authorization headers from error text."""
    out = text
    if secret:
        out = out.replace(secret, "***")
    out = re.sub(r"(?i)(authorization\s*[:=]\s*(?:bearer|token|key)\s+)\S+", r"\1***", out)
    return " ".join(out.split())[:500]


class HttpJobBackend(RenderBackend):
    name = "http_job"
    kinds = frozenset({"video", "image", "scene3d", "fx"})

    def __init__(
        self,
        out_dir: Path,
        *,
        submit_url: str | None = None,
        status_url_template: str | None = None,
        api_key_env: str | None = None,
        auth_scheme: str | None = None,
        cost_per_job_usd: Any = None,
        max_usd: Any = Decimal("0.0"),
        dry_run: bool = False,
        allow_loopback: bool = False,
        timeout_s: float = 1800.0,
        poll_s: float = 2.0,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.out_dir = Path(out_dir)
        self.submit_url = (submit_url if submit_url is not None else os.environ.get("FRAMECRAFT_HTTP_JOB_SUBMIT_URL", "")).strip()
        self.status_url_template = (
            status_url_template if status_url_template is not None else os.environ.get("FRAMECRAFT_HTTP_JOB_STATUS_URL", "")
        ).strip()
        env_name = (api_key_env or os.environ.get("FRAMECRAFT_HTTP_JOB_API_KEY_ENV") or DEFAULT_API_KEY_ENV).strip()
        if not ENV_NAME_RX.fullmatch(env_name):
            raise ValueError(f"invalid api_key_env name {env_name!r}")
        self.api_key_env = env_name
        self.auth_scheme = (auth_scheme or os.environ.get("FRAMECRAFT_HTTP_JOB_AUTH_SCHEME") or "Bearer").strip()
        raw_cost = cost_per_job_usd if cost_per_job_usd is not None else os.environ.get("FRAMECRAFT_HTTP_JOB_COST_USD", DEFAULT_COST_USD)
        self.cost_per_job_usd = _to_usd(raw_cost, field="cost_per_job_usd")
        self.max_usd = _to_usd(max_usd, field="max_usd")
        self.dry_run = bool(dry_run)
        self.allow_loopback = bool(allow_loopback)
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self._open = opener or build_safe_opener().open
        self._sleep = sleep
        self._clock = clock

    def _token(self) -> str:
        """Read API key strictly from environment variables (never hardcoded or persisted)."""
        return os.environ.get(self.api_key_env, "").strip()

    def _validate_url(self, url: str, label: str) -> None:
        if not url:
            raise BackendError(f"http_job: {label} is not configured")
        local = is_local(url)
        if local and local_gpu_disabled() and not self.allow_loopback:
            raise BackendError(f"http_job: {label} points to localhost while local GPU is disabled")
        if local and not self.allow_loopback:
            raise BackendError(f"http_job: {label} points to localhost; pass allow_loopback=True for local tunnel testing")
        if not local and not url.startswith("https://"):
            raise BackendError(f"http_job: remote {label} must use https")

    def estimate_cost(self, job: JobSpec) -> Decimal:
        """Estimate job cost in USD prior to submission."""
        unit_cost = _to_usd(job.params.get("cost_per_job_usd", self.cost_per_job_usd), field="cost_per_job_usd")
        units_raw = job.params.get("cost_units", 1)
        if isinstance(units_raw, bool) or not isinstance(units_raw, (int, float, Decimal)) or float(units_raw) <= 0:
            raise ValueError("params.cost_units must be a positive number")
        return (unit_cost * Decimal(str(units_raw))).quantize(Decimal("0.0001"))

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        if not job.prompt.strip() and not job.params.get("payload"):
            out.append("prompt or params.payload is required")
        try:
            self.estimate_cost(job)
        except ValueError as e:
            out.append(str(e))
        return out

    def workflow(self, job: JobSpec) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": job.id,
            "project": job.project,
            "kind": job.kind,
            "prompt": job.prompt,
            "negative_prompt": job.negative_prompt,
            "width": job.width,
            "height": job.height,
            "fps": job.fps,
            "num_frames": job.num_frames,
            "seed": job.seed,
        }
        if isinstance(extra := job.params.get("payload"), dict):
            payload["input"] = extra
        return payload

    def estimate_report(self, job: JobSpec) -> dict[str, Any]:
        est = self.estimate_cost(job)
        host = urllib.parse.urlsplit(self.submit_url).netloc if self.submit_url else ""
        return {
            "dry_run": True,
            "job_id": job.id,
            "estimated_usd": str(est),
            "max_usd": str(self.max_usd),
            "within_budget": est <= self.max_usd,
            "api_key_env": self.api_key_env,
            "api_key_set": bool(self._token()),
            "submit_host": host,
            "payload": self.workflow(job),
        }

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata=self.estimate_report(job))

    def _request(self, method: str, url: str, body: dict[str, Any] | None = None, *, send_auth: bool = True) -> bytes:
        token = self._token()
        headers: dict[str, str] = {"Accept": "application/json"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if send_auth and token:
            headers["Authorization"] = f"{self.auth_scheme} {token}" if self.auth_scheme else token
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._open(req, timeout=min(self.timeout_s, 120.0)) as r:
                raw = r.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise BackendError(f"http_job: response exceeded {MAX_RESPONSE_BYTES >> 20} MB limit")
                return raw
        except urllib.error.HTTPError as e:
            try:
                said = e.read(1000).decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                said = ""
            raise BackendError(f"http_job: HTTP {e.code} {mask_secret(said, token)}") from None
        except (OSError, http.client.HTTPException) as e:
            raise BackendError(f"http_job: request failed: {mask_secret(str(e), token)}") from None

    def _json_request(self, method: str, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = self._request(method, url, body=body, send_auth=True)
        try:
            obj = json.loads(raw)
        except ValueError:
            raise BackendError("http_job: endpoint returned invalid JSON") from None
        if not isinstance(obj, dict):
            raise BackendError("http_job: endpoint returned non-object JSON")
        return obj

    def _resolve_status_url(self, remote_id: str, submit_res: dict[str, Any]) -> str:
        if isinstance(s_url := submit_res.get("status_url"), str) and s_url.strip():
            # Only trust status_url on the same origin as submit_url so API keys are never sent elsewhere
            base = urllib.parse.urlsplit(self.submit_url)
            cand = urllib.parse.urlsplit(s_url.strip())
            if (cand.scheme, cand.netloc) != (base.scheme, base.netloc):
                raise BackendError("http_job: status_url points to a different host; refused")
            return s_url.strip()
        if not self.status_url_template:
            raise BackendError("http_job: set FRAMECRAFT_HTTP_JOB_STATUS_URL or return status_url from submit endpoint")
        return self.status_url_template.format(job_id=urllib.parse.quote(remote_id, safe=""))

    def _fetch_output(self, status_res: dict[str, Any]) -> bytes:
        if isinstance(b64 := status_res.get("output_base64"), str) and b64:
            try:
                return base64.b64decode(b64, validate=True)
            except ValueError:
                raise BackendError("http_job: invalid output_base64 payload") from None
        url = status_res.get("output_url") or (status_res.get("output", {}).get("url") if isinstance(status_res.get("output"), dict) else None)
        if not isinstance(url, str) or not url.strip():
            raise BackendError("http_job: completed job returned neither output_url nor output_base64")
        url = url.strip()
        self._validate_url(url, "output_url")
        # Never forward API credentials to a third-party artifact host
        same_host = urllib.parse.urlsplit(url).netloc == urllib.parse.urlsplit(self.submit_url).netloc
        return self._request("GET", url, body=None, send_auth=same_host)

    def submit(self, job: JobSpec, *, dry_run: bool | None = None) -> RenderResult:
        self.check(job)
        est = self.estimate_cost(job)
        is_dry = self.dry_run if dry_run is None else bool(dry_run)
        if is_dry:
            return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata=self.estimate_report(job))

        # Hard --max-usd budget lock BEFORE any network traffic
        if est > self.max_usd:
            raise BudgetLimitError(
                f"{job.id}: estimated cost {est} USD exceeds --max-usd budget lock ({self.max_usd} USD); "
                "pass an explicit --max-usd limit to authorize spending"
            )

        self._validate_url(self.submit_url, "submit_url")
        if self.status_url_template:
            self._validate_url(self.status_url_template.format(job_id="probe"), "status_url_template")

        res = self._json_request("POST", self.submit_url, self.workflow(job))
        remote_id = str(res.get("job_id") or res.get("id") or res.get("request_id") or "").strip()
        if not remote_id:
            raise BackendError("http_job: submit endpoint did not return a job_id / id / request_id")

        status_url = self._resolve_status_url(remote_id, res)
        self._validate_url(status_url, "status_url")

        deadline = self._clock() + self.timeout_s
        state = res
        while True:
            st = str(state.get("status", "")).strip().lower()
            if st in ("succeeded", "completed", "done"):
                break
            if st in ("failed", "error", "canceled", "cancelled"):
                detail = mask_secret(str(state.get("error") or state.get("detail") or st), self._token())
                raise BackendError(f"http_job: remote job {remote_id} failed: {detail}")
            if self._clock() >= deadline:
                raise BackendError(f"http_job: remote job {remote_id} timed out after {self.timeout_s:g} s")
            self._sleep(self.poll_s)
            state = self._json_request("GET", status_url)

        raw = self._fetch_output(state)
        if not raw:
            raise BackendError(f"http_job: remote job {remote_id} returned empty output")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".png" if job.kind == "image" else ".mp4"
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
            metadata={
                "remote_id": remote_id,
                "estimated_usd": str(est),
                "max_usd": str(self.max_usd),
                "api_key_env": self.api_key_env,
            },
        )
