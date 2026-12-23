"""Google Colab adapter: writes a ready-to-run notebook with the job filled in. Open it in Colab and choose Run all.

Colab has no public job API for personal accounts, so submit() ends at a bundle on disk; it never drives a browser.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from pydantic import Field

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .comfy_remote import IMAGE_MODELS, VIDEO_MODELS, ComfyParams, build_workflow, comfy_errors, input_name
from .threejs_fx import HEX

TEMPLATES = Path(__file__).parent / "colab_templates"
BLENDER, COMFY = TEMPLATES / "blender_3d_studio.ipynb", TEMPLATES / "comfyui_cloud_start_end.ipynb"


class BlenderParams(Strict):
    """params of a scene3d job. model_glb is a file name inside the job's Drive folder; empty uses a placeholder cylinder."""
    model_glb: str = Field(default="", pattern=r"^(?:[\w-]+\.glb)?$")
    samples: int = Field(default=128, ge=1, le=4096)
    orbit_deg: float = Field(default=40, ge=-360, le=360)
    background: str = Field(default="#C9CDD0", pattern=HEX)
    subject_color: str = Field(default="#B9C4C9", pattern=HEX)


def job_document(job: JobSpec) -> dict:
    """What the notebook receives. Contains no local paths."""
    d = {"id": job.id, "kind": job.kind, "width": job.width, "height": job.height, "fps": job.fps, "num_frames": job.num_frames, "seed": job.seed}
    if job.kind == "scene3d":
        return d | BlenderParams(**job.params).model_dump()
    inputs = {}
    if job.kind == "video":
        inputs[input_name(job, "start")] = job.frames.start_sha256
        if job.frames.end:
            inputs[input_name(job, "end")] = job.frames.end_sha256
    return d | {"inputs": inputs, "models": VIDEO_MODELS if job.kind == "video" else IMAGE_MODELS, "workflow": build_workflow(job)}


def fill(template: Path, document: dict) -> dict:
    """Replace the cell tagged "parameters" (papermill convention)."""
    nb = json.loads(template.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if "parameters" in c["metadata"].get("tags", [])]
    if len(cells) != 1:
        raise ValueError(f"{template.name} needs exactly one cell tagged parameters")
    cells[0]["source"] = ["import json\n", f"JOB = json.loads({json.dumps(document, ensure_ascii=False)!r})"]
    return nb


class ColabBackend(RenderBackend):
    name = "colab"
    kinds = frozenset({"scene3d", "video", "image"})

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        if job.kind == "scene3d":
            try:
                BlenderParams(**job.params)
            except (ValueError, TypeError) as e:
                out.append(str(e))
            return out
        out += comfy_errors(job)
        # The notebook downloads a fixed, hash-checked model list, so other engines and file names would fail in Colab.
        if not out and (job.kind == "video" and ComfyParams(**job.params).engine != "wan" or ComfyParams(**job.params).files):
            out.append("the Colab notebook runs the default Wan or FLUX models only")
        return out

    def workflow(self, job: JobSpec) -> dict:
        nb = json.loads((BLENDER if job.kind == "scene3d" else COMFY).read_text(encoding="utf-8"))
        return {"cells": [c["source"] for c in nb["cells"]], "job": job_document(job)}

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"job": job_document(job)})

    def submit(self, job: JobSpec) -> RenderResult:
        """Write <out_dir>/<job id>/ with the notebook and input frames. Upload the folder to Drive as MyDrive/framecraft/<job id>."""
        doc = self.plan(job).metadata["job"]
        folder = self.out_dir / job.id
        if folder.exists():
            raise BackendError(f"{folder.name} already exists; use a new job id")
        folder.mkdir(parents=True)
        nb = folder / f"{job.id}.ipynb"
        nb.write_text(json.dumps(fill(BLENDER if job.kind == "scene3d" else COMFY, doc), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        files = [nb]
        for slot in ("start", "end"):
            src = getattr(job.frames, slot) if job.kind == "video" else None
            if src:
                files.append(Path(shutil.copyfile(src, folder / input_name(job, slot))))
        return RenderResult(job_id=job.id, backend=self.name, status="planned", outputs=tuple(files),
                            metadata={"next": f"upload the folder to MyDrive/framecraft/{job.id}, open the notebook in Colab, Run all"})
