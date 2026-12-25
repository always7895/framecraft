"""Every living process below one of ours, so that a program can be ended together with what it started.

Windows is asked directly: on a busy machine taskkill can need longer than anybody wants to wait for the end of a program that hangs."""
from __future__ import annotations

import os
import subprocess
from contextlib import suppress
from pathlib import Path

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    class _Entry(ctypes.Structure):  # PROCESSENTRY32W
        _fields_ = [("dwSize", wintypes.DWORD), ("cntUsage", wintypes.DWORD), ("pid", wintypes.DWORD), ("heap", ctypes.c_void_p), ("module", wintypes.DWORD),
                    ("threads", wintypes.DWORD), ("parent", wintypes.DWORD), ("priority", wintypes.LONG), ("flags", wintypes.DWORD), ("name", wintypes.WCHAR * 260)]

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _kernel.CreateToolhelp32Snapshot.argtypes, _kernel.CreateToolhelp32Snapshot.restype = (wintypes.DWORD, wintypes.DWORD), wintypes.HANDLE
    _kernel.Process32FirstW.argtypes = _kernel.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_Entry))
    _kernel.OpenProcess.argtypes, _kernel.OpenProcess.restype = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD), wintypes.HANDLE
    _kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4)
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)

    def _table() -> list[tuple[int, int]]:
        """(process, parent)"""
        snapshot = _kernel.CreateToolhelp32Snapshot(0x2, 0)  # TH32CS_SNAPPROCESS
        if snapshot == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            e, rows = _Entry(dwSize=ctypes.sizeof(_Entry)), []
            more = _kernel.Process32FirstW(snapshot, ctypes.byref(e))
            while more:
                rows.append((e.pid, e.parent))
                more = _kernel.Process32NextW(snapshot, ctypes.byref(e))
            return rows
        finally:
            _kernel.CloseHandle(snapshot)

    def _born(pid: int) -> int | None:
        if not (h := _kernel.OpenProcess(0x1000, False, pid)):  # PROCESS_QUERY_LIMITED_INFORMATION
            return None
        try:
            t = [wintypes.FILETIME() for _ in range(4)]
            return t[0].dwHighDateTime << 32 | t[0].dwLowDateTime if _kernel.GetProcessTimes(h, *map(ctypes.byref, t)) else None
        finally:
            _kernel.CloseHandle(h)

    def _is_child(pid: int, parent: int) -> bool:
        """Windows keeps the number of a parent that is gone and gives it to somebody else. A child is never older than its parent."""
        a, b = _born(parent), _born(pid)
        return a is not None and b is not None and a <= b
else:
    def _table() -> list[tuple[int, int]]:
        if os.path.isdir("/proc/self"):
            rows = []
            for d in os.listdir("/proc"):
                with suppress(OSError, ValueError, IndexError):  # not a process, or it has just ended
                    rows.append((int(d), int(Path("/proc", d, "stat").read_text(errors="replace").rpartition(")")[2].split()[1])))
            return rows
        # one -o for both would make the second name the heading of the first
        out = subprocess.run(["ps", "-A", "-o", "pid=", "-o", "ppid="], capture_output=True, stdin=subprocess.DEVNULL, timeout=10).stdout
        return [(int(a), int(b)) for a, b in (r.split() for r in out.decode().splitlines())]

    def _is_child(pid: int, parent: int) -> bool:
        return True  # an orphan gets a new parent at once


# shortcut: a child whose own parent has ended already is not found; use a job object and process groups, as studio/tree.py does, if that ever happens
def below(pid: int) -> list[int]:
    rows, found = _table(), [pid]
    for parent in found:  # grows while it is read
        found += [a for a, b in rows if b == parent and a not in found and _is_child(a, parent)]
    return found[1:]
