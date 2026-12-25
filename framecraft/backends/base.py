"""Backend-neutral job, frame-lock and result types."""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from framecraft.media import sha256_file, sha256_json

SHA256 = r"^[0-9a-f]{64}$"
CACHE_VERSION = 1  # raise it when a default of JobSpec changes its meaning, or when finished shots must be rendered again
SAFE_ID = r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$"  # ids become file names


class BackendError(RuntimeError):
    """The job was refused or failed. The message says why."""


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Quiet(Strict):
    """Fields named in NEW are written only when they are used, so an older FrameCraft can still read a file that does not need them."""
    NEW: ClassVar[frozenset[str]] = frozenset()

    @model_serializer(mode="wrap")
    def _leave_out(self, handler):
        unused = {k for k in self.NEW if getattr(self, k) == type(self).model_fields[k].default}
        return {k: v for k, v in handler(self).items() if k not in unused}


class Versioned(Strict):
    """A file format with a version. A file without the field is version 1; a file from a newer FrameCraft is refused, never half read."""
    SUPPORTED: ClassVar[int] = 1
    schema_version: int = Field(default=1, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _version(cls, d):
        if isinstance(d, dict) and isinstance(v := d.get("schema_version", 1), int) and v > cls.SUPPORTED:
            raise ValueError(f"schema_version {v} of this {cls.__name__} is newer than {cls.SUPPORTED}, the latest this FrameCraft reads; upgrade framecraft-studio")
        return d


class SourceRef(Strict):
    """A file somebody provided. A plain path is accepted and means the whole file."""
    path: Path
    sha256: str | None = Field(default=None, pattern=SHA256)  # checked when given
    in_s: float = Field(default=0, ge=0)                      # start inside the file, for clips
    asset_id: str | None = Field(default=None, pattern=SAFE_ID)  # its entry in the assets of the brief, for the licence

    @model_validator(mode="before")
    @classmethod
    def _path(cls, d):
        return {"path": d} if isinstance(d, (str, Path)) else d

    def errors(self) -> list[str]:
        if not self.path.is_file():
            return [f"missing {self.path.name}"]
        return [f"hash mismatch {self.path.name}"] if self.sha256 and sha256_file(self.path) != self.sha256 else []


class StartEndFrameSpec(Strict):
    """Files are pinned by hash so a replaced keyframe can never be rendered by mistake."""
    start: Path
    start_sha256: str = Field(pattern=SHA256)
    end: Path | None = None
    end_sha256: str | None = Field(default=None, pattern=SHA256)

    @model_validator(mode="after")
    def _pair(self):
        if (self.end is None) != (self.end_sha256 is None):
            raise ValueError("end and end_sha256 must be given together")
        if self.end_sha256 == self.start_sha256:
            raise ValueError("start and end frames are identical")
        return self

    @classmethod
    def lock(cls, start, end=None) -> StartEndFrameSpec:
        return cls(start=start, start_sha256=sha256_file(start), end=end, end_sha256=sha256_file(end) if end else None)

    def errors(self) -> list[str]:
        out = []
        for slot, path, want in (("start", self.start, self.start_sha256), ("end", self.end, self.end_sha256)):
            if path is None:
                continue
            if not path.is_file():
                out.append(f"{slot} frame missing: {path.name}")
            elif sha256_file(path) != want:
                out.append(f"{slot} frame hash mismatch: {path.name}")
        return out


class JobSpec(Quiet):
    id: str = Field(pattern=SAFE_ID)
    project: str = Field(pattern=SAFE_ID)
    kind: Literal["video", "image", "image_edit", "scene3d", "fx"]
    prompt: str = ""
    negative_prompt: str = ""
    frames: StartEndFrameSpec | None = None
    edit_from: Path | None = None
    edit_from_sha256: str | None = Field(default=None, pattern=SHA256)
    width: int = Field(default=1080, ge=16, le=4096, multiple_of=2)
    height: int = Field(default=1920, ge=16, le=4096, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    num_frames: int = Field(default=96, ge=1)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    params: dict[str, Any] = {}
    refs: tuple[SourceRef, ...] = ()
    NEW: ClassVar[frozenset[str]] = frozenset({"refs"})

    @model_validator(mode="after")
    def _edit(self):
        if (self.kind == "image_edit") != (self.edit_from is not None) or (self.edit_from is None) != (self.edit_from_sha256 is None):
            raise ValueError("image_edit needs edit_from and edit_from_sha256; other kinds must not set them")
        return self

    def errors(self) -> list[str]:
        out = self.frames.errors() if self.frames else []
        if self.edit_from and (not self.edit_from.is_file() or sha256_file(self.edit_from) != self.edit_from_sha256):
            out.append(f"edit_from missing or hash mismatch: {self.edit_from.name}")
        for ref in self.refs:
            out += ref.errors()
        return out


def cache_key(engine: str, job: JobSpec, workflow: Any) -> str:
    """Defaults are left out, so a new optional field in JobSpec does not throw away finished shots."""
    # params.rights only says what is known about a licence; learning more about it must not cost a second rendering
    data = job.model_dump(mode="json", exclude_defaults=True, exclude={"params": {"rights"}})
    return sha256_json({"cache_version": CACHE_VERSION, "engine": engine, "job": data, "workflow": sha256_json(workflow)})


class RenderResult(Strict):
    job_id: str
    backend: str
    status: Literal["planned", "submitted", "succeeded"]  # failures raise BackendError
    outputs: tuple[Path, ...] = ()
    credits_spent: int = 0
    metadata: dict[str, Any] = {}


class RenderBackend(ABC):
    name: str
    kinds: frozenset[str]

    def validate(self, job: JobSpec) -> list[str]:
        """All problems at once. Subclasses extend this list."""
        return ([] if job.kind in self.kinds else [f"{self.name} cannot render kind {job.kind}"]) + job.errors()

    def check(self, job: JobSpec) -> None:
        if errors := self.validate(job):
            raise BackendError(f"{job.id}: " + "; ".join(errors))

    def workflow(self, job: JobSpec) -> Any:
        """What turns the job into pictures besides the job itself: a graph, recipe or script. Its hash is part of the cache key."""
        return None

    def rights(self, job: JobSpec) -> dict[str, str] | None:
        """License fields and model of the result for provenance.json. None: the engine list decides."""
        return None

    def resume(self, job: JobSpec) -> RenderResult | None:
        """The result of an earlier submit() that is already paid for. None: there is none, call submit()."""
        return None

    @abstractmethod
    def plan(self, job: JobSpec) -> RenderResult:
        """Validate and describe the work. Never touches the network or spends credits."""

    @abstractmethod
    def submit(self, job: JobSpec) -> RenderResult:
        """Do the work or hand it to the cloud."""
