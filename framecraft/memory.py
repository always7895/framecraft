"""How much memory this process may use, and whether to work in the "low" profile.

low: films and gates one after the other, FFmpeg with two threads and a short lookahead, speech recognition in a process of its own that ends
when it is done. The film keeps its full size and quality settings. "auto" chooses low at 6 GiB or less.
"""
# Standard library only: doctor uses this on a broken install.
from __future__ import annotations

import os
import sys
from pathlib import Path

PROFILES = ("auto", "standard", "low")
LOW_UP_TO = 6 * 1024**3
CGROUP = Path("/sys/fs/cgroup/memory.max")
_low: bool | None = None  # None: nobody chose yet


def host() -> int | None:
    """Physical memory in bytes. None when the system does not say."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32), *((n, ctypes.c_uint64) for n in ("total", "free", "p1", "p2", "v1", "v2", "x"))]
        s = Status(length=ctypes.sizeof(Status))
        return s.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError):
        return None


def container() -> int | None:
    """The limit of the container, from cgroup v2. A container still sees the physical memory of its host."""
    # shortcut: the group mounted at the root, which is the container; read /proc/self/cgroup if limits of plain systemd units have to count too
    try:
        return int(CGROUP.read_text(encoding="ascii"))
    except (OSError, ValueError):  # no cgroup v2, or "max"
        return None


def usable() -> int | None:
    return min((x for x in (host(), container()) if x), default=None)


def use(profile: str) -> bool:
    """Choose for this process. Returns whether it is low."""
    global _low
    if profile not in PROFILES:
        raise ValueError(f"unknown memory profile {profile!r}, choose from {', '.join(PROFILES)}")
    _low = profile == "low" or profile == "auto" and (usable() or LOW_UP_TO + 1) <= LOW_UP_TO
    return _low


def low() -> bool:
    return use("auto") if _low is None else _low


def describe() -> str:
    size = usable()
    limit = ", limited by the container" if size and size == container() else ""
    return f"{'low' if low() else 'standard'}, {f'{size / 1024**3:.1f} GiB usable' if size else 'size unknown'}{limit}"


def add_option(parser) -> None:
    parser.add_argument("--memory-profile", choices=PROFILES, default="auto", help="low: one step at a time, for 6 GiB or less; auto looks at the machine and its container")
