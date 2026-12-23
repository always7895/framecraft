"""A child process with everything it starts, so that all of it can be ended even when the child itself is gone already.

POSIX: a session of its own. Windows: a job object. taskkill /T would not do there, because it finds children through their parent only while that one lives."""
from __future__ import annotations

import contextlib
import os
import signal
import subprocess

if os.name == "nt":
    import ctypes
    from ctypes import wintypes

    _kernel, _nt = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("ntdll")
    _kernel.CreateJobObjectW.argtypes, _kernel.CreateJobObjectW.restype = (ctypes.c_void_p, wintypes.LPCWSTR), wintypes.HANDLE
    _kernel.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
    _kernel.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    _nt.NtResumeProcess.argtypes = (wintypes.HANDLE,)
    CREATE_SUSPENDED = 0x4

    class Tree(subprocess.Popen):
        def __init__(self, command: list[str], **k):
            self.job = _kernel.CreateJobObjectW(None, None)
            if not self.job:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                super().__init__(command, creationflags=CREATE_SUSPENDED, **k)  # it starts nothing before it belongs to the job
            except BaseException:
                self.release()
                raise
            if not _kernel.AssignProcessToJobObject(self.job, int(self._handle)) or _nt.NtResumeProcess(int(self._handle)) < 0:
                e = ctypes.WinError(ctypes.get_last_error())
                self.kill()
                self.wait()
                self.release()
                raise e

        def kill_all(self) -> None:
            _kernel.TerminateJobObject(self.job, 1)

        def release(self) -> None:
            _kernel.CloseHandle(self.job)
else:
    class Tree(subprocess.Popen):
        def __init__(self, command: list[str], **k):
            super().__init__(command, start_new_session=True, **k)

        def kill_all(self) -> None:
            with contextlib.suppress(ProcessLookupError, PermissionError):  # macOS says the second for a group of zombies
                os.killpg(self.pid, signal.SIGKILL)

        def release(self) -> None:
            pass
