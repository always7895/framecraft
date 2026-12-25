"""Unified cache keying, atomic writes, low-memory parallel preprocessing, and size-capped eviction.

Keys combine source file SHA256s, filter/parameter specs, FFmpeg version banner, `memory.low()` profile,
and font / LUT SHA256s. All writes land in a `.part` temp file and swap atomically via `os.replace`.
"""
from __future__ import annotations

import os
import uuid
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

from framecraft import __version__, memory
from framecraft.media import run, sha256_file, sha256_json, tool

T = TypeVar("T")
R = TypeVar("R")
GB = 1024**3


@lru_cache(maxsize=4)
def ffmpeg_version() -> str:
    """First line of `ffmpeg -version`, cached per process."""
    try:
        return run([tool("ffmpeg"), "-version"], timeout=30).stdout.decode("utf-8", "replace").splitlines()[0]
    except (OSError, RuntimeError, IndexError):
        return ""


def cache_digest(
    *,
    sources: Sequence[Path | str] = (),
    filters: Any = None,
    font: Path | str | None = None,
    lut: Path | str | None = None,
    extra: Any = None,
) -> str:
    """Deterministic SHA256 cache key covering sources, filters, ffmpeg, memory.low(), font, and LUT."""
    src_hashes = [sha256_file(p) if Path(p).is_file() else "" for p in dict.fromkeys(Path(s) for s in sources)]
    font_hash = sha256_file(font) if font and Path(font).is_file() else ""
    lut_val = sha256_file(lut) if isinstance(lut, Path) and lut.is_file() else (sha256_file(lut) if isinstance(lut, str) and Path(lut).is_file() else str(lut or ""))
    payload = {
        "framecraft": __version__,
        "ffmpeg": ffmpeg_version(),
        "memory_low": memory.low(),
        "sources": src_hashes,
        "filters": filters,
        "font_sha256": font_hash,
        "lut": lut_val,
        "extra": extra,
    }
    return sha256_json(payload)


def atomic_cache_write(dest: Path, producer: Callable[[Path], None]) -> Path:
    """Write a cache artifact via a `.part` sibling and atomically swap into `dest`."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{dest.stem}.{uuid.uuid4().hex[:8]}.part{dest.suffix}")
    try:
        producer(part)
        if not part.is_file():
            raise RuntimeError(f"cache producer did not write {part.name}")
        os.replace(part, dest)
        return dest
    finally:
        part.unlink(missing_ok=True)


def parallel_preprocess(items: Iterable[T], fn: Callable[[T], R], *, max_workers: int = 4) -> list[R]:
    """Run preprocessing items with `max_workers=1` locked under `memory.low()`."""
    seq = list(items)
    if not seq:
        return []
    workers = 1 if memory.low() else max(1, int(max_workers))
    if workers == 1 or len(seq) == 1:
        return [fn(x) for x in seq]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, seq))


def enforce_max_gb(root: Path, max_gb: float, *, apply: bool = True) -> list[Path]:
    """Return (and optionally unlink) oldest `cache` files when total cache bytes exceed `max_gb`."""
    if max_gb < 0:
        raise ValueError("max_gb cannot be negative")
    from framecraft import clean

    items = clean.find(Path(root), categories=("cache",), days=0)
    limit_bytes = int(max_gb * GB)
    total = sum(x.size for x in items)
    if total <= limit_bytes:
        return []
    # Evict oldest mtime first
    ordered = sorted(items, key=lambda x: x.path.stat().st_mtime)
    evicted: list[Path] = []
    for item in ordered:
        if total <= limit_bytes:
            break
        if apply:
            item.path.unlink(missing_ok=True)
        evicted.append(item.path)
        total -= item.size
    return evicted
