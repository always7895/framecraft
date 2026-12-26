"""Generic async cloud HTTP Submit+Poll backend (Modal, Replicate, fal, RunPod, or custom endpoints).

Configuration via constructor arguments or environment variables:
  - REELFORGE_HTTP_JOB_SUBMIT_URL   (e.g. https://api.example.com/v1/jobs)
  - REELFORGE_HTTP_JOB_STATUS_URL   (template containing {job_id}, e.g. https://api.example.com/v1/jobs/{job_id})
  - REELFORGE_HTTP_JOB_API_KEY_ENV  (name of env var holding API token; default REELFORGE_HTTP_JOB_API_KEY)
  - REELFORGE_HTTP_JOB_AUTH_SCHEME  (Authorization prefix, e.g. Bearer, Token, Key; default Bearer)
  - REELFORGE_HTTP_JOB_COST_USD     (estimated USD cost per job; default 0.25)

Hard safety locks:
  1. Mandatory `--max-usd` budget lock: defaults to 0.0 USD. Any submit whose estimated cost exceeds `max_usd`
     raises `BudgetLimitError` before touching the network.
  2. `dry_run=True` returns a structured cost/request estimate report without touching the network.
  3. All network traffic routes through `reelforge.net_guard` (SSRF, metadata IP, DNS rebinding, no redirects).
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

from reelforge.media import sha256_file, sha256_json
from reelforge.net_guard import build_safe_opener, is_local

from .base import BackendError, JobSpec, RenderBackend, RenderResult
from .cloud_ledger import CloudJobLedger, probe_worker_instance_id, probe_worker_receipt
from .registry import local_gpu_disabled

DEFAULT_API_KEY_ENV = "REELFORGE_HTTP_JOB_API_KEY"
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
        ledger: CloudJobLedger | None = None,
        worker_instance_id: str = "",
    ):
        self.out_dir = Path(out_dir)
        self.submit_url = (submit_url if submit_url is not None else os.environ.get("REELFORGE_HTTP_JOB_SUBMIT_URL", "")).strip()
        self.status_url_template = (
            status_url_template if status_url_template is not None else os.environ.get("REELFORGE_HTTP_JOB_STATUS_URL", "")
        ).strip()
        env_name = (api_key_env or os.environ.get("REELFORGE_HTTP_JOB_API_KEY_ENV") or DEFAULT_API_KEY_ENV).strip()
        if not ENV_NAME_RX.fullmatch(env_name):
            raise ValueError(f"invalid api_key_env name {env_name!r}")
        self.api_key_env = env_name
        self.auth_scheme = (auth_scheme or os.environ.get("REELFORGE_HTTP_JOB_AUTH_SCHEME") or "Bearer").strip()
        raw_cost = cost_per_job_usd if cost_per_job_usd is not None else os.environ.get("REELFORGE_HTTP_JOB_COST_USD", DEFAULT_COST_USD)
        self.cost_per_job_usd = _to_usd(raw_cost, field="cost_per_job_usd")
        self.max_usd = _to_usd(max_usd, field="max_usd")
        self.dry_run = bool(dry_run)
        self.allow_loopback = bool(allow_loopback)
        self.timeout_s = float(timeout_s)
        self.poll_s = float(poll_s)
        self._open = opener or build_safe_opener().open
        self._sleep = sleep
        self._clock = clock
        self.ledger = ledger or CloudJobLedger(self.out_dir / "cloud_ledger.json")
        self.worker_instance_id = worker_instance_id.strip()

    @classmethod
    def for_platform(cls, platform_id: str, out_dir: Path, **kwargs: Any) -> HttpJobBackend:
        """Instantiate an idempotent budget-locked HttpJobBackend from the 47-platform KNOWN_CLOUD_PLATFORMS catalog."""
        from reelforge.providers import KNOWN_CLOUD_PLATFORMS
        key = platform_id.strip().lower()
        if key not in KNOWN_CLOUD_PLATFORMS:
            raise ValueError(f"unknown cloud platform {platform_id!r}")
        prof = KNOWN_CLOUD_PLATFORMS[key]
        if prof.integration_mode in ("staged_ingest", "batch_notebook"):
            raise ValueError(f"platform {platform_id!r} uses {prof.integration_mode} (not direct HTTP queue): {prof.tos_note}")
        base = kwargs.pop("base_url", None) or prof.default_base_url
        if not base:
            raise ValueError(f"platform {platform_id!r} needs an explicit base_url (e.g. your Modal/Colab Pro HTTPS endpoint)")
        submit_path = kwargs.pop("submit_path", "/v1/jobs")
        status_path = kwargs.pop("status_path", "/v1/jobs/{job_id}")
        return cls(
            out_dir,
            submit_url=base.rstrip("/") + "/" + submit_path.lstrip("/"),
            status_url_template=base.rstrip("/") + "/" + status_path.lstrip("/"),
            api_key_env=kwargs.pop("api_key_env", None) or prof.api_key_env or DEFAULT_API_KEY_ENV,
            **kwargs,
        )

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
        if job.frames is not None:
            frames_d: dict[str, Any] = {"start_sha256": job.frames.start_sha256, "start_name": job.frames.start.name}
            if job.frames.end is not None:
                frames_d["end_sha256"] = job.frames.end_sha256
                frames_d["end_name"] = job.frames.end.name
            payload["frames"] = frames_d
        if job.refs:
            payload["refs"] = [
                {"name": r.path.name, "sha256": r.sha256 or (sha256_file(r.path) if r.path.is_file() else "")}
                for r in job.refs
            ]
        if isinstance(extra := job.params.get("payload"), dict):
            payload["input"] = extra
        return payload

    def _wire_payload(self, job: JobSpec) -> dict[str, Any]:
        """Expand content-addressed frames/refs to base64 right before network dispatch (kept out of workflow hash)."""
        body = self.workflow(job)
        if job.frames is not None and job.frames.start.is_file():
            body["start_image_b64"] = base64.b64encode(job.frames.start.read_bytes()).decode("ascii")
            if job.frames.end is not None and job.frames.end.is_file():
                body["end_image_b64"] = base64.b64encode(job.frames.end.read_bytes()).decode("ascii")
        if job.refs:
            body["ref_images_b64"] = [
                base64.b64encode(r.path.read_bytes()).decode("ascii")
                for r in job.refs
                if r.path.is_file()
            ]
        return body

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
            raise BackendError("http_job: set REELFORGE_HTTP_JOB_STATUS_URL or return status_url from submit endpoint")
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

    def _origin(self) -> str:
        u = urllib.parse.urlsplit(self.submit_url)
        return f"{u.scheme}://{u.netloc}"

    def _auth_headers(self) -> dict[str, str]:
        tok = self._token()
        if tok and self.submit_url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            return {"Authorization": f"{self.auth_scheme} {tok}" if self.auth_scheme else tok}
        return {}

    def _write_output(self, job: JobSpec, raw: bytes) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ext = ".png" if job.kind == "image" else ".mp4"
        out = self.out_dir / f"{job.id}{ext}"
        part = out.with_name(f"{out.name}.part")
        try:
            part.write_bytes(raw)
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
        return out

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

        wf = self.workflow(job)
        req_hash = sha256_json(wf)
        origin = self._origin()
        auth_h = self._auth_headers()
        worker_id = self.worker_instance_id or probe_worker_instance_id(origin, opener=self._open, headers=auth_h)

        # Resume check: if this request was already submitted (even under a rotated Colab Pro / RunPod URL),
        # query /reelforge/receipts/<request_sha256> on the current worker before ever re-submitting.
        prev = self.ledger.find(job_id=job.id, project=job.project, request_sha256=req_hash, worker_instance_id=worker_id)
        if prev is not None and prev.get("status") in ("submitting", "submitted", "succeeded"):
            receipt = probe_worker_receipt(origin, req_hash, opener=self._open, headers=auth_h)
            if receipt is not None:
                st = str(receipt.get("status", "")).strip().lower()
                if st in ("succeeded", "completed", "done"):
                    raw = self._fetch_output(receipt)
                    if not raw:
                        raise BackendError(f"http_job: resumed job {job.id} returned empty output")
                    out = self._write_output(job, raw)
                    self.ledger.update(prev["id"], status="succeeded", output_sha256=sha256_file(out), endpoint_host=urllib.parse.urlsplit(origin).netloc)
                    return RenderResult(
                        job_id=job.id,
                        backend=self.name,
                        status="succeeded",
                        outputs=(out,),
                        metadata={
                            "remote_id": str(receipt.get("job_id") or prev.get("remote_id") or req_hash[:12]),
                            "resumed": True,
                            "worker_instance_id": worker_id,
                            "estimated_usd": str(est),
                            "max_usd": str(self.max_usd),
                            "api_key_env": self.api_key_env,
                        },
                    )
                if st in ("queued", "running", "pending", "processing"):
                    remote_id = str(receipt.get("job_id") or prev.get("remote_id") or "").strip()
                    if remote_id:
                        status_url = self._resolve_status_url(remote_id, receipt)
                        return self._poll_to_finish(job, prev["id"], remote_id, status_url, est, worker_id, resumed=True)

        entry = self.ledger.begin(
            backend=self.name,
            job_id=job.id,
            project=job.project,
            request_payload=wf,
            usd=est,
            max_usd=self.max_usd,
            worker_instance_id=worker_id,
            endpoint_host=urllib.parse.urlsplit(origin).netloc,
        )

        wire = self._wire_payload(job)
        wire["request_sha256"] = req_hash
        try:
            res = self._json_request("POST", self.submit_url, wire)
        except BackendError:
            raise
        remote_id = str(res.get("job_id") or res.get("id") or res.get("request_id") or "").strip()
        if not remote_id:
            self.ledger.update(entry["id"], status="rejected")
            raise BackendError("http_job: submit endpoint did not return a job_id / id / request_id")

        status_url = self._resolve_status_url(remote_id, res)
        self._validate_url(status_url, "status_url")
        self.ledger.update(entry["id"], status="submitted", remote_id=remote_id, status_url=status_url)
        return self._poll_to_finish(job, entry["id"], remote_id, status_url, est, worker_id, initial_state=res, resumed=False)

    def _poll_to_finish(
        self,
        job: JobSpec,
        entry_id: str,
        remote_id: str,
        status_url: str,
        est: Decimal,
        worker_id: str,
        *,
        initial_state: dict[str, Any] | None = None,
        resumed: bool = False,
    ) -> RenderResult:
        deadline = self._clock() + self.timeout_s
        state = initial_state if initial_state is not None else self._json_request("GET", status_url)
        while True:
            st = str(state.get("status", "")).strip().lower()
            if st in ("succeeded", "completed", "done"):
                break
            if st in ("failed", "error", "canceled", "cancelled"):
                detail = mask_secret(str(state.get("error") or state.get("detail") or st), self._token())
                self.ledger.update(entry_id, status="failed")
                raise BackendError(f"http_job: remote job {remote_id} failed: {detail}")
            if self._clock() >= deadline:
                raise BackendError(f"http_job: remote job {remote_id} timed out after {self.timeout_s:g} s")
            self._sleep(self.poll_s)
            state = self._json_request("GET", status_url)

        raw = self._fetch_output(state)
        if not raw:
            raise BackendError(f"http_job: remote job {remote_id} returned empty output")
        out = self._write_output(job, raw)
        self.ledger.update(entry_id, status="succeeded", output_sha256=sha256_file(out))
        return RenderResult(
            job_id=job.id,
            backend=self.name,
            status="succeeded",
            outputs=(out,),
            metadata={
                "remote_id": remote_id,
                "resumed": resumed,
                "worker_instance_id": worker_id,
                "estimated_usd": str(est),
                "max_usd": str(self.max_usd),
                "api_key_env": self.api_key_env,
            },
        )
