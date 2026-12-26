"""Google Flow adapter: pacing, per-project mutex, frame locks and credit conservation.

Google Flow has no public API. This module decides whether and when a job may be sent; the caller supplies a FlowTransport
that performs the send and reads the balance. Policy numbers are defaults observed for one account tier, not a vendor contract.
"""
from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Protocol

from pydantic import Field

from reelforge.media import atomic_write_json, is_media, read_image, sha256_file

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict


class FlowPolicy(Strict):
    video_cost: int = Field(default=24, gt=0)
    global_gap_s: float = Field(default=241, gt=0)          # between any two sends
    wave_max: int = Field(default=5, ge=1)
    wave_cooldown_s: float = Field(default=50 * 60, gt=0)   # last paid send of a wave to first paid send of the next
    daily_topup: int = Field(default=50, ge=0)
    utc_offset_h: float = 8              # calendar day used for the top-up allowance

    def cost(self, kind: str) -> int:
        return self.video_cost if kind == "video" else 0


class FlowHalted(BackendError):
    """The ledger does not explain the balance, or a login/CAPTCHA wall was hit. Nothing is sent until a person calls clear_halt()."""


class FlowChallengeError(FlowHalted):
    """Raised when a Flow transport encounters a login wall or CAPTCHA; halts immediately with zero automatic retry."""


class FlowNotReady(BackendError):
    def __init__(self, reason: str, retry_at: float | None = None):
        super().__init__(reason)
        self.retry_at = retry_at


def next_slot(policy: FlowPolicy, sends: Sequence[tuple[float, bool]], paid: bool, now: float) -> float:
    """Earliest legal send time. sends: (time, is_paid) in time order. Shared by the live gate and the DAG scheduler."""
    t = max(now, sends[-1][0] + policy.global_gap_s) if sends else now
    if not paid:
        return t
    times = [s for s, p in sends if p]
    wave = 0
    for i, s in enumerate(times):
        wave = wave + 1 if i and s - times[i - 1] < policy.wave_cooldown_s else 1
    return max(t, times[-1] + policy.wave_cooldown_s) if wave >= policy.wave_max else t


class FlowTransport(Protocol):
    def read_balance(self) -> int: ...
    def send(self, payload: dict) -> str:
        """Send once and return a remote id. Must not retry on its own."""


class FlowGate:
    """Persistent state machine: READY -> SENDING -> READY, or HALTED when credits cannot be explained."""

    def __init__(self, state_path: Path, policy: FlowPolicy | None = None, clock: Callable[[], float] = time.time):
        self.path, self.policy, self.clock = Path(state_path), policy or FlowPolicy(), clock

    @contextmanager
    def locked(self):
        """One process at a time. A crash leaves the lock behind on purpose: a send may have gone out."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = self.path.with_name(self.path.name + ".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            raise FlowNotReady(f"another process holds {lock.name}; delete it only after checking Flow for a stray send") from None
        try:
            os.close(fd)
            yield
        finally:
            lock.unlink()

    def load(self) -> dict:
        if self.path.is_file():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return {"balance": None, "balance_day": None, "topup_days": [], "sends": [], "owed": 0, "uncertain": 0, "busy": {}, "halted": None}

    def save(self, s: dict) -> None:
        atomic_write_json(self.path, s)

    def day(self, t: float) -> str:
        return datetime.fromtimestamp(t, UTC).astimezone(timezone(timedelta(hours=self.policy.utc_offset_h))).date().isoformat()

    def state(self) -> str:
        s = self.load()
        return "HALTED" if s["halted"] else "SENDING" if s["uncertain"] else "READY"

    def reconcile(self, s: dict, balance: int) -> None:
        """balance change must equal -(known sends) + top-ups, with at most one top-up per calendar day.
        An uncertain send (transport raised) may or may not have been charged; the balance decides which."""
        now = self.clock()
        if s["halted"]:
            raise FlowHalted(s["halted"])
        today = datetime.fromisoformat(self.day(now)).date()
        if s["balance"] is not None:
            first = datetime.fromisoformat(s["balance_day"]).date()
            free = [d for i in range((today - first).days + 1) if (d := (first + timedelta(i)).isoformat()) not in s["topup_days"]]
            delta = balance - s["balance"]
            topup = self.policy.daily_topup
            match = sorted((k, extra) for extra in sorted({0, s["uncertain"]}) for k in range(len(free) + 1) if delta == topup * k - s["owed"] - extra)
            if not match:
                maybe = f" or -{s['owed'] + s['uncertain']}" if s["uncertain"] else ""
                s["halted"] = (f"credits not conserved: {s['balance']} -> {balance} ({delta:+d}), "
                               f"expected -{s['owed']}{maybe} plus at most {len(free)} top-up(s) of {topup}")
                self.save(s)
                raise FlowHalted(s["halted"])
            # earliest free days first keeps every later assignment possible
            s["topup_days"] = sorted({*s["topup_days"], *free[:match[0][0]]})[-60:]
        s.update(balance=balance, balance_day=today.isoformat(), owed=0, uncertain=0)

    def observe(self, balance: int) -> None:
        with self.locked():
            s = self.load()
            self.reconcile(s, balance)
            self.save(s)

    def clear_halt(self, balance: int, reason: str) -> None:
        """Human override: accept the current balance as the new baseline and clear stale halted busy locks."""
        if not reason.strip():
            raise ValueError("a reason is required")
        with self.locked():
            s = self.load()
            s.setdefault("overrides", []).append({"time": self.clock(), "was": s["halted"], "balance": balance, "reason": reason})
            s.update(halted=None, balance=balance, balance_day=self.day(self.clock()), owed=0, uncertain=0, busy={})
            self.save(s)

    def halt(self, reason: str) -> None:
        """Persist an immediate HALT state (e.g. login wall, CAPTCHA, or account alert) blocking all future sends."""
        with self.locked():
            s = self.load()
            s["halted"] = reason.strip() or "halted by transport"
            self.save(s)

    def release(self, project: str, job_id: str) -> None:
        """Call when the remote job has finished, so the project may send its next one."""
        with self.locked():
            s = self.load()
            if s["busy"].get(project) != job_id:
                raise BackendError(f"{project} is not held by {job_id}")
            del s["busy"][project]
            self.save(s)

    def complete(self, project: str, job_id: str, new_balance: int) -> None:
        """Atomically verify project lock ownership, reconcile new_balance, and release the project lock."""
        with self.locked():
            s = self.load()
            if s["busy"].get(project) != job_id:
                raise BackendError(f"{project} is not held by {job_id}")
            self.reconcile(s, new_balance)
            del s["busy"][project]
            self.save(s)

    def send(self, job: JobSpec, payload: dict, transport: FlowTransport) -> tuple[str, int]:
        cost, paid = self.policy.cost(job.kind), job.kind == "video"
        with self.locked():
            s, now = self.load(), self.clock()
            if s["halted"]:
                raise FlowHalted(s["halted"])
            if any(x["job"] == job.id for x in s["sends"]):
                raise BackendError(f"{job.id} was already sent; use a new id for a deliberate retake")
            if held := s["busy"].get(job.project):
                raise FlowNotReady(f"project {job.project} is busy with {held}")
            at = next_slot(self.policy, [(x["t"], x["cost"] > 0) for x in s["sends"]], paid, now)
            if at > now:
                raise FlowNotReady(f"next slot in {at - now:.0f} s", at)
            try:
                bal = transport.read_balance()
            except FlowChallengeError as e:
                s["halted"] = f"challenge halted before send: {e}"
                self.save(s)
                raise FlowHalted(s["halted"]) from None
            self.reconcile(s, bal)
            if s["balance"] < cost:
                self.save(s)
                raise BackendError(f"balance {s['balance']} is below cost {cost}")
            # Record the intent first: after a crash the send still counts for pacing and is never repeated blindly.
            s["sends"].append({"job": job.id, "project": job.project, "t": now, "cost": cost})
            s["busy"][job.project] = job.id
            s["uncertain"] = cost
            self.save(s)
            try:
                remote = transport.send(payload)
            except FlowChallengeError as e:
                s["halted"] = f"challenge halted during send: {e}"
                self.save(s)
                raise FlowHalted(s["halted"]) from None
            if isinstance(transport, StagedFlowTransport):
                # Staged outbox write has not been submitted in Flow yet: keep cost in uncertain so
                # reconcile() accepts either 0 (not submitted / cancelled) or -cost (submitted by human).
                s["owed"], s["uncertain"] = 0, cost
            else:
                s["owed"], s["uncertain"] = cost, 0
            self.save(s)
            return remote, cost


class StagedFlowTransport:
    """ToS-safe human-in-the-loop Flow transport: writes staged request files to outbox/ and reads human-logged
    balance receipts & downloaded clips from inbox/. Never drives browsers, scrapes cookies, or bypasses CAPTCHA."""

    def __init__(self, outbox: Path, inbox: Path):
        self.outbox, self.inbox = Path(outbox), Path(inbox)

    def read_balance(self) -> int:
        receipt = self.inbox / "balance.json"
        if not receipt.is_file():
            raise FlowNotReady(f"write current Flow balance to {receipt.name} (e.g. {{\"balance\": 100}})")
        data = json.loads(receipt.read_text(encoding="utf-8"))
        if data.get("captcha") or data.get("login_required") or data.get("challenge"):
            raise FlowChallengeError("human reported login wall or CAPTCHA in Flow; stopping immediately")
        last_mark = self.outbox / "_last_staged.json"
        if last_mark.is_file():
            staged_info = json.loads(last_mark.read_text(encoding="utf-8"))
            if data.get("after_job") != staged_info.get("job_id") and receipt.stat().st_mtime_ns < last_mark.stat().st_mtime_ns:
                raise FlowNotReady(
                    f"waiting for human to update {receipt.name} after staged send {staged_info.get('job_id')}"
                )
        bal = data.get("balance")
        if not isinstance(bal, int) or isinstance(bal, bool) or bal < 0:
            raise BackendError(f"{receipt.name}: balance must be a non-negative integer")
        return bal

    def send(self, payload: dict) -> str:
        self.outbox.mkdir(parents=True, exist_ok=True)
        job_id = str(payload["job_id"])
        atomic_write_json(self.outbox / f"{job_id}.request.json", payload)
        atomic_write_json(self.outbox / "_last_staged.json", {"job_id": job_id, "time": time.time()})
        return f"staged:{job_id}"


class FlowBackend(RenderBackend):
    name = "flow"
    kinds = frozenset({"video", "image", "image_edit"})

    def __init__(self, gate: FlowGate, transport: FlowTransport | None = None):
        self.gate, self.transport = gate, transport

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        if not job.prompt.strip():
            out.append("prompt is empty")
        if job.kind == "video" and not (job.frames and (job.frames.end or job.params.get("start_only") is True)):
            out.append("video needs a start and end frame, or params.start_only = true")
        if job.frames and job.frames.end and job.params.get("start_only"):
            out.append("start_only is set but an end frame is given")
        return out

    def payload(self, job: JobSpec) -> dict:
        p = {
            "job_id": job.id,
            "kind": job.kind,
            "prompt": job.prompt,
            "seed": job.seed,
            "num_frames": job.num_frames,
            "fps": job.fps,
            "credits": self.gate.policy.cost(job.kind),
            "aspect": "9:16" if job.height > job.width else ("1:1" if job.width == job.height else "16:9"),
        }
        if job.edit_from:
            p |= {"edit_from": str(job.edit_from), "edit_from_sha256": job.edit_from_sha256}
        if job.frames:
            p |= {k: str(v) if isinstance(v, Path) else v for k, v in job.frames.model_dump(exclude_none=True).items()}
        return p

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        s, now = self.gate.load(), self.gate.clock()
        at = next_slot(self.gate.policy, [(x["t"], x["cost"] > 0) for x in s["sends"]], job.kind == "video", now)
        return RenderResult(job_id=job.id, backend=self.name, status="planned",
                            metadata={"payload": self.payload(job), "wait_s": at - now, "state": self.gate.state()})

    def submit(self, job: JobSpec) -> RenderResult:
        if self.transport is None:
            raise BackendError("no FlowTransport configured; plan() works offline or pass StagedFlowTransport")
        self.check(job)
        remote, cost = self.gate.send(job, self.payload(job), self.transport)
        return RenderResult(job_id=job.id, backend=self.name, status="submitted", credits_spent=cost, metadata={"remote_id": remote})

    def resume(self, job: JobSpec, artifact: Path | None = None, new_balance: int | None = None) -> RenderResult | None:
        """Complete a previously submitted Flow job (RenderBackend-compatible optional args).

        When called with `resume(job)` alone by Autopilot.render(), checks StagedFlowTransport inbox if present
        and returns None if no human-delivered artifact is ready yet.
        """
        if artifact is None or new_balance is None:
            if isinstance(self.transport, StagedFlowTransport):
                ext = ".png" if job.kind in ("image", "image_edit") else ".mp4"
                cand = self.transport.inbox / f"{job.id}{ext}"
                if cand.is_file() and (self.transport.inbox / "balance.json").is_file():
                    bal = self.transport.read_balance()
                    return self.resume(job, cand, bal)
            return None
        art = Path(artifact)
        if not art.is_file():
            raise FileNotFoundError(f"missing delivered Flow artifact {art.name}")
        if job.kind == "video" and not is_media(art):
            raise ValueError(f"{art.name} is not a valid video container")
        if job.kind in ("image", "image_edit"):
            read_image(art)
        self.gate.complete(job.project, job.id, new_balance)
        return RenderResult(
            job_id=job.id,
            backend=self.name,
            status="succeeded",
            outputs=(art,),
            metadata={"sha256": sha256_file(art), "balance": new_balance, "state": self.gate.state()},
        )
