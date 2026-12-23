"""Headless Blender on this machine. Uses the same job document and the same scene script as the Colab notebook.

Switch between cloud and local by changing the backend class; the JobSpec stays the same. Put model_glb in <out_dir>/<job id>/,
as you would in the Drive folder. Finds Blender through FRAMECRAFT_BLENDER or PATH. The default device is the CPU.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from framecraft.media import Encoder, probe

from .base import BackendError, JobSpec, RenderBackend, RenderResult
from .colab import BLENDER, BlenderParams, job_document


def scene_script() -> str:
    """The Blender script embedded in the notebook, so cloud and local renders cannot drift apart."""
    cells = ["".join(c["source"]) for c in json.loads(BLENDER.read_text(encoding="utf-8"))["cells"]]
    return next(c for c in cells if c.startswith('SCENE = r"""')).split('"""')[1]


class BlenderLocalBackend(RenderBackend):
    name = "blender_local"
    kinds = frozenset({"scene3d"})

    def __init__(self, out_dir: Path, blender: str | None = None, device: Literal["CPU", "GPU"] = "CPU", timeout_s: float = 6 * 3600):
        """GPU needs OptiX or CUDA and fails when neither exists; it never falls back silently."""
        self.out_dir, self.device, self.timeout_s = Path(out_dir).resolve(), device, timeout_s
        self.blender = blender or os.environ.get("FRAMECRAFT_BLENDER") or shutil.which("blender")

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            BlenderParams(**job.params)
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out

    def command(self, job: JobSpec) -> list[str]:
        d = self.out_dir / job.id
        return [self.blender or "blender", "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(d / "scene.py"), "--",
                str(d / "job.json"), str(d / "frames"), str(d), self.device]

    def workflow(self, job: JobSpec) -> str:
        return scene_script()

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"job": job_document(job), "command": self.command(job)})

    def submit(self, job: JobSpec) -> RenderResult:
        """Render to <out_dir>/<job id>.mp4. A second call after an interruption continues with the missing frames."""
        meta = self.plan(job).metadata
        if not self.blender:
            raise BackendError("Blender not found; install it or set FRAMECRAFT_BLENDER. ColabBackend renders the same job in the cloud")
        folder, doc = self.out_dir / job.id, json.dumps(meta["job"], ensure_ascii=False)
        frames, saved = folder / "frames", folder / "job.json"
        if model := meta["job"]["model_glb"]:
            if not (folder / model).is_file():
                raise BackendError(f"put {model} in the job folder first")
        if saved.is_file() and saved.read_text(encoding="utf-8") != doc:
            raise BackendError(f"{job.id} was rendered with other parameters; use a new job id")
        frames.mkdir(parents=True, exist_ok=True)
        saved.write_text(doc, encoding="utf-8", newline="\n")
        (folder / "scene.py").write_text(scene_script(), encoding="utf-8", newline="\n")
        with open(folder / "blender.log", "wb") as log:
            code = subprocess.run(meta["command"], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=self.timeout_s).returncode
        files = sorted(frames.glob("*.png"))
        if code or len(files) != job.num_frames:
            raise BackendError(f"Blender exit code {code}, {len(files)} of {job.num_frames} frames; see blender.log in the job folder")
        out = self.out_dir / f"{job.id}.mp4"
        with Encoder(out, job.width, job.height, job.fps, images=True) as enc:
            for f in files:
                enc.write(f.read_bytes())
        if (got := probe(out)["frames"]) != job.num_frames:
            raise BackendError(f"encoded {got} frames, expected {job.num_frames}")
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata=meta)
