"""ComfyUI on this machine (default http://127.0.0.1:8188, or FRAMECRAFT_COMFY_LOCAL_URL). Same jobs and workflows as comfy_remote.

  python -m framecraft.backends.comfy_local            show the queue, read-only

The server must be running and hold the models named in the workflow. plan() works without it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .base import BackendError, JobSpec, RenderResult
from .comfy_remote import ComfyRemoteBackend, is_local

DEFAULT_URL = "http://127.0.0.1:8188"


class ComfyLocalBackend(ComfyRemoteBackend):
    name = "comfy_local"

    def __init__(self, out_dir: Path, url: str | None = None, *, max_pending: int = 0, timeout_s: float = 7200, poll_s: float = 2):
        """max_pending: how many jobs of other programs may already be queued. The default shares the GPU only when it is idle."""
        url = url or os.environ.get("FRAMECRAFT_COMFY_LOCAL_URL") or DEFAULT_URL
        if not is_local(url):
            raise BackendError("comfy_local only talks to this machine; use comfy_remote for another host")
        super().__init__(out_dir, url, allow_loopback=True, timeout_s=timeout_s, poll_s=poll_s)
        self._token = None  # the remote token is never sent to a local server
        self.max_pending = max_pending

    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        q = self.queue_status()
        if (busy := len(q["running"]) + len(q["pending"])) > self.max_pending:
            raise BackendError(f"ComfyUI already has {busy} jobs, limit {self.max_pending}; try again later or raise max_pending")
        return super().submit(job)


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        print(json.dumps(ComfyLocalBackend(Path("out")).queue_status(), indent=1))
    except BackendError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
