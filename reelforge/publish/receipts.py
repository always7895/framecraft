"""What was sent, per user and not per output folder: ~/.reelforge/receipts.json, or REELFORGE_STATE_DIR.

One record per f"{platform}:{account_id}:{video_sha256}". A record is written before anything is sent and again as soon as the platform
returns an id, so a crash can be followed up. Two locks of the operating system, which it releases when a process dies:
a short one around every change of the file, and one per film that is held while the film is being sent.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Literal

from reelforge.backends.base import Strict, Versioned
from reelforge.env import env_get
from reelforge.media import atomic_write_json

if os.name == "nt":
    import msvcrt

    def _try_lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
else:
    import fcntl

    def _try_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)


class Receipt(Strict):
    platform: str
    account_id: str
    sha256: str
    brief_id: str = ""
    variant: str = ""
    status: Literal["sending", "processing", "drafted", "published", "failed", "unknown"] = "sending"
    remote_id: str = ""        # upload, container or post id, saved the moment it is known
    post_id: str = ""
    final_sent: bool = False   # the request that makes the post exist has been sent
    detail: str = ""
    time: int = 0
    earlier: tuple[str, ...] = ()  # posts of the same film that --force-republish went past

    @property
    def key(self) -> str:
        return f"{self.platform}:{self.account_id}:{self.sha256}"


class Book(Versioned):
    receipts: dict[str, Receipt] = {}


def _migrate_legacy_ledgers(new_dir: Path, legacy_dir: Path) -> None:
    """Copy historical receipts.json / fal_ledger.json from ~/.framecraft once so idempotency is never lost on rename."""
    if not legacy_dir.is_dir():
        return
    for name in ("receipts.json", "fal_ledger.json"):
        src = legacy_dir / name
        dst = new_dir / name
        if src.is_file() and not dst.exists():
            new_dir.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{name}.{os.getpid()}.mig")
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
            fd = os.open(str(tmp), flags, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(src.read_bytes())
                f.flush()
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, dst)


def state_dir() -> Path:
    if raw := env_get("STATE_DIR"):
        return Path(raw)
    new_dir = Path.home() / ".reelforge"
    _migrate_legacy_ledgers(new_dir, Path.home() / ".framecraft")
    return new_dir


class Receipts:
    def __init__(self, folder: Path | None = None):
        self.folder = Path(folder or state_dir())
        self.path = self.folder / "receipts.json"

    @contextmanager
    def _lock(self, name: str, wait_s: float) -> Iterator[bool]:
        """True when the lock was taken. Lock files stay on disk; only the lock counts."""
        (self.folder / "locks").mkdir(parents=True, exist_ok=True)
        fd = os.open(self.folder / "locks" / name, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            end = time.monotonic() + wait_s
            while True:
                try:
                    _try_lock(fd)
                    break
                except OSError:
                    if time.monotonic() >= end:
                        yield False
                        return
                    time.sleep(0.05)
            yield True
        finally:
            os.close(fd)  # releases the lock

    def sending(self, key: str):
        """Held while a film is being sent. False: another process is sending it right now."""
        return self._lock(hashlib.sha256(key.encode()).hexdigest()[:32], 0)

    def _load(self) -> dict[str, Receipt]:
        return Book.model_validate(json.loads(self.path.read_text(encoding="utf-8"))).receipts if self.path.is_file() else {}

    @contextmanager
    def _book_lock(self) -> Iterator[None]:
        with self._lock("receipts", 30) as got:
            if not got:
                raise OSError("receipts.json is locked by another process")
            yield

    def read(self) -> dict[str, Receipt]:
        with self._book_lock():  # Windows cannot replace a file that somebody is reading
            return self._load()

    @contextmanager
    def _edit(self) -> Iterator[dict[str, Receipt]]:
        with self._book_lock():
            book = self._load()
            yield book
            atomic_write_json(self.path, Book(receipts=book).model_dump(mode="json"))

    def claim(self, new: Receipt, *, force: bool = False) -> Receipt | None:
        """Write the record and return None, or return the record that stands in the way: the same file, or another encode of the same
        brief and variant, on the same account."""
        with self._edit() as book:
            same = [r for r in book.values() if (r.platform, r.account_id) == (new.platform, new.account_id) and r.status != "failed"
                    and (r.sha256 == new.sha256 or new.brief_id and (r.brief_id, r.variant) == (new.brief_id, new.variant))]
            if same and not force:
                return next((r for r in same if r.key == new.key), same[0])
            old = book.get(new.key)
            earlier = (*old.earlier, *([x] if (x := old.post_id or old.remote_id) else [])) if old else ()
            book[new.key] = new.model_copy(update={"time": int(time.time()), "earlier": earlier})
        return None

    def update(self, key: str, **changes) -> None:
        with self._edit() as book:
            book[key] = Receipt.model_validate({**book[key].model_dump(), **changes, "time": int(time.time())})
