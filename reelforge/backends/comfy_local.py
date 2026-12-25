"""ComfyUI on this machine (default http://127.0.0.1:8188, or REELFORGE_COMFY_LOCAL_URL). Same jobs and workflows as comfy_remote.

  python -m reelforge.backends.comfy_local            show the queue, read-only

The server must be running and hold the models named in the workflow. plan() works without it.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Collection
from pathlib import Path

from reelforge import vram
from reelforge.env import env_get

from .base import BackendError, JobSpec, RenderResult
from .comfy_remote import ComfyRemoteBackend, is_local
from .registry import local_gpu_disabled

DEFAULT_URL = "http://127.0.0.1:8188"


class ComfyLocalBackend(ComfyRemoteBackend):
    name = "comfy_local"

    def __init__(self, out_dir: Path, url: str | None = None, *, max_pending: int = 0, timeout_s: float = 7200, poll_s: float = 2,
                 force_resend: Collection[str] = ()):
        """max_pending: how many jobs of other programs may already be queued. The default shares the GPU only when it is idle."""
        url = url or env_get("COMFY_LOCAL_URL") or DEFAULT_URL
        if not is_local(url):
            raise BackendError("comfy_local only talks to this machine; use comfy_remote for another host")
        super().__init__(out_dir, url, allow_loopback=True, timeout_s=timeout_s, poll_s=poll_s, force_resend=force_resend)
        self._token = None  # the remote token is never sent to a local server
        self.max_pending = max_pending

    def free_vram(self, *, force: bool = False) -> bool:
        """Unload ComfyUI models and release VRAM when the queue is idle."""
        return vram.free_comfy_vram(self.url, force=force)

    def submit(self, job: JobSpec) -> RenderResult:
        if local_gpu_disabled():
            raise BackendError("comfy_local blocked because local GPU is disabled")
        self.check(job)
        if done := self.resume(job):  # its own run may be the one that keeps the queue busy
            return done
        self.refuse_busy(self.max_pending)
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
