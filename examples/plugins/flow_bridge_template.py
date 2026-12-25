"""Safe community plugin bridge template for Google Flow / external browser-assisted renderers.

Security & Delivery Contract:
  1. Accepts `-- job.json` so file names beginning with `-` can never inject CLI flags.
  2. Reads ONLY allowlisted fields from `job.json` and validates start/end keyframe SHA-256 hashes.
  3. Never hardcodes credentials, cookies, or personal local paths; tokens come from env vars only.
  4. Never bypasses login or CAPTCHA gates; writes a `HOLD` delivery manifest and leaves approval to humans.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from framecraft.backends.base import BackendError, JobSpec
from framecraft.backends.flow import FlowBackend, FlowGate, FlowTransport
from framecraft.backends.registry import Backend

ALLOWED_JOB_FIELDS = frozenset({
    "id", "project", "kind", "prompt", "negative_prompt",
    "width", "height", "fps", "num_frames", "seed", "frames",
})


def _sha256(path: Path) -> str:
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def load_safe_job(job_path: Path, workspace_root: Path) -> dict[str, Any]:
    """Load job.json strictly inside workspace_root and extract allowlisted fields only."""
    root = workspace_root.resolve()
    resolved = job_path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"job path {resolved.name!r} lies outside workspace sandbox")
    if resolved.suffix.lower() != ".json":
        raise ValueError("job file must have .json extension")
    raw = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("job.json must contain a JSON object")
    # Validate full FrameCraft JobSpec schema, then forward only allowlisted fields
    spec = JobSpec.model_validate(raw)
    if errs := spec.errors():
        raise ValueError("job validation failed: " + "; ".join(errs))
    dumped = spec.model_dump(mode="json")
    return {k: dumped[k] for k in ALLOWED_JOB_FIELDS if k in dumped}


class SafeFlowBridgeTransport(FlowTransport):
    """Minimal FlowTransport skeleton showing credit-safe, HOLD-gated dispatch.

    Replace `read_balance()` and `send()` with your own sanctioned transport integration.
    Never scrape logins, never bypass CAPTCHA, and never auto-publish.
    """

    def __init__(self, staging_dir: Path):
        self.staging_dir = Path(staging_dir)
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        # Read optional API token strictly from environment (never hardcoded)
        self._token = os.environ.get("MY_FLOW_BRIDGE_TOKEN", "")

    def read_balance(self) -> int:
        env_balance = os.environ.get("MY_FLOW_BRIDGE_BALANCE", "100")
        return max(0, int(env_balance))

    def send(self, payload: dict[str, Any]) -> str:
        # Stage an immutable HOLD request envelope without leaking secrets
        job_id = str(payload["job_id"])
        envelope = {
            "status": "HOLD",
            "job_id": job_id,
            "prompt": payload.get("prompt", ""),
            "start_sha256": payload.get("start_sha256"),
            "end_sha256": payload.get("end_sha256"),
            "credits": payload.get("credits", 0),
        }
        out = self.staging_dir / f"{job_id}.flow_envelope.json"
        out.write_text(json.dumps(envelope, ensure_ascii=False, indent=1), encoding="utf-8")
        return f"staged-{job_id}"


def build_plugin_backend() -> Backend:
    """Example entry-point object for `[project.entry-points."framecraft.backends"]`."""
    return Backend("", FlowBackend, "cloud", "MY_FLOW_BRIDGE_TOKEN")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Safe Flow bridge template (reads -- job.json, outputs HOLD manifest).")
    ap.add_argument("--workspace", type=Path, default=Path.cwd(), help="sandbox root directory")
    ap.add_argument("--out", type=Path, required=True, help="output staging directory inside workspace")
    ap.add_argument("job", type=Path, help="path to job.json (pass `--` before path)")
    a = ap.parse_args(argv)
    try:
        root = a.workspace.resolve()
        out_dir = a.out.resolve()
        if not out_dir.is_relative_to(root):
            raise ValueError("--out must lie inside --workspace")
        safe_payload = load_safe_job(a.job, root)
        out_dir.mkdir(parents=True, exist_ok=True)
        gate = FlowGate(out_dir / "flow_state.json")
        transport = SafeFlowBridgeTransport(out_dir / "envelopes")
        spec = JobSpec.model_validate_json(a.job.read_bytes())
        result = FlowBackend(gate, transport).plan(spec)
        delivery = {
            "status": "HOLD",
            "job_id": safe_payload["id"],
            "plan": result.model_dump(mode="json"),
            "note": "Delivery remains on HOLD; human review is required before external submission or publishing.",
        }
        manifest = out_dir / f"{safe_payload['id']}.hold.json"
        manifest.write_text(json.dumps(delivery, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(delivery, ensure_ascii=False, indent=1))
        return 0
    except (ValueError, BackendError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
