"""Unified idempotent write-ahead CloudJobLedger supporting URL rotation & resume across cloud workers.

Works across Colab Pro HTTPS Workers, RunPod, Modal, Replicate, fal.ai, Kling, Runway, Luma, ComfyUI Remote,
and generic HttpJobBackend endpoints:
  - Writes `submitting` BEFORE network dispatch so interrupted runs never silently double-submit or double-bill.
  - Records both `worker_instance_id` (persistent across Colab Pro / RunPod tunnel URL rotations) and `request_sha256`
    so reconnecting on a fresh HTTPS URL checks `/reelforge/receipts/<request_sha256>` before ever re-submitting.
  - Tracks per-project USD spend (`submitting` / `submitted` / `succeeded` / `failed` count; `rejected` costs 0).
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from reelforge.media import atomic_write_json, sha256_json
from reelforge.publish.receipts import Receipts, state_dir

from .base import BackendError


def _to_usd(val: Any) -> Decimal:
    try:
        d = Decimal(str(val))
    except (InvalidOperation, ValueError):
        raise ValueError(f"invalid USD amount {val!r}") from None
    if not d.is_finite() or d < 0:
        raise ValueError(f"USD amount must be non-negative, got {val!r}")
    return d


class CloudJobLedger:
    """Atomic, file-locked write-ahead ledger for remote cloud GPU and API jobs."""

    def __init__(self, path: Path | None = None):
        base = Path(path) if path is not None else (state_dir() / "cloud_ledger.json")
        self.path = base
        self._lock = Receipts(self.path.parent)._lock

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            rows = data["requests"]
            if not isinstance(rows, list):
                raise TypeError("requests must be a list")
            return rows
        except (ValueError, KeyError, TypeError):
            raise BackendError(f"{self.path.name} is damaged; repair it before sending paid cloud jobs") from None

    @contextmanager
    def edit(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_name = self.path.stem
        with self._lock(lock_name, 30) as got:
            if not got:
                raise BackendError(f"{self.path.name} is locked by another process")
            rows = self._load()
            before = json.dumps(rows, sort_keys=True)
            yield rows
            if json.dumps(rows, sort_keys=True) != before:
                atomic_write_json(self.path, {"schema_version": 1, "requests": rows})

    def spent_usd(self, project: str) -> Decimal:
        """Total estimated/actual USD across all non-rejected requests for a project."""
        with self.edit() as rows:
            return sum(
                (_to_usd(r.get("usd", "0")) for r in rows if r.get("project") == project and r.get("status") != "rejected"),
                Decimal("0"),
            )

    def find(
        self,
        *,
        job_id: str,
        project: str,
        request_sha256: str,
        worker_instance_id: str = "",
    ) -> dict[str, Any] | None:
        """Find latest non-rejected entry matching request_sha256 (optionally bound to worker_instance_id)."""
        with self.edit() as rows:
            for r in reversed(rows):
                if r.get("status") == "rejected":
                    continue
                if r.get("request_sha256") == request_sha256 and r.get("project") == project and r.get("job_id") == job_id:
                    if worker_instance_id and r.get("worker_instance_id") and r.get("worker_instance_id") != worker_instance_id:
                        continue
                    return dict(r)
        return None

    def begin(
        self,
        *,
        backend: str,
        job_id: str,
        project: str,
        request_payload: dict[str, Any],
        usd: Decimal,
        max_usd: Decimal,
        worker_instance_id: str = "",
        endpoint_host: str = "",
    ) -> dict[str, Any]:
        """Atomically verify project budget and persist a `submitting` row BEFORE touching the network."""
        req_hash = sha256_json(request_payload)
        with self.edit() as rows:
            already = sum(
                (_to_usd(r.get("usd", "0")) for r in rows if r.get("project") == project and r.get("status") != "rejected"),
                Decimal("0"),
            )
            if already + usd > max_usd:
                raise BackendError(
                    f"{job_id}: projected project spend {already + usd} USD exceeds --max-usd budget lock ({max_usd} USD)"
                )
            row = {
                "id": uuid.uuid4().hex,
                "backend": backend,
                "job_id": job_id,
                "project": project,
                "request_sha256": req_hash,
                "worker_instance_id": worker_instance_id,
                "endpoint_host": endpoint_host,
                "remote_id": "",
                "status_url": "",
                "usd": str(usd),
                "status": "submitting",
                "output_sha256": "",
                "created_at": round(time.time(), 3),
                "updated_at": round(time.time(), 3),
            }
            rows.append(row)
            return dict(row)

    def update(self, entry_id: str, **changes: Any) -> dict[str, Any]:
        with self.edit() as rows:
            for r in rows:
                if r.get("id") == entry_id:
                    r.update(changes)
                    r["updated_at"] = round(time.time(), 3)
                    return dict(r)
        raise BackendError(f"cloud ledger entry {entry_id} not found")


def probe_worker_receipt(
    base_url: str,
    request_sha256: str,
    *,
    opener: Any,
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
) -> dict[str, Any] | None:
    """Query `/reelforge/receipts/<request_sha256>` on a reconnected HTTPS worker after URL rotation.

    Returns parsed JSON receipt dict when the worker already completed or queued this request, else None on 404.
    """
    url = base_url.rstrip("/") + f"/reelforge/receipts/{urllib.parse.quote(request_sha256, safe='')}"
    req = urllib.request.Request(url, headers={"Accept": "application/json", **(headers or {})}, method="GET")
    try:
        with opener(req, timeout=timeout) as r:
            raw = r.read(1024 * 1024)
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None
        raise BackendError(f"worker receipt probe HTTP {e.code}") from None
    except (OSError, ValueError):
        return None


def probe_worker_instance_id(
    base_url: str,
    *,
    opener: Any,
    headers: dict[str, str] | None = None,
    timeout: float = 10.0,
) -> str:
    """Read persistent `worker_instance_id` from `/reelforge/health` if exposed by a Colab Pro / RunPod worker."""
    url = base_url.rstrip("/") + "/reelforge/health"
    req = urllib.request.Request(url, headers={"Accept": "application/json", **(headers or {})}, method="GET")
    try:
        with opener(req, timeout=timeout) as r:
            obj = json.loads(r.read(65536))
        if isinstance(obj, dict) and isinstance(obj.get("worker_instance_id"), str):
            return obj["worker_instance_id"].strip()
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return os.environ.get("REELFORGE_WORKER_INSTANCE_ID", "").strip()
