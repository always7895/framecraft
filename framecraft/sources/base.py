"""Clips from source plugins, for shots with fetch. FrameCraft has none of its own; see docs/PLUGINS.md.

A plugin is somebody else's program. It may say where a clip comes from and that its use is forbidden. It cannot say that its use is allowed:
that is recorded as unknown, and a commercial film stays blocked until the brief declares the rights itself.
"""
from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from framecraft import plugins
from framecraft.backends.base import BackendError, SourceRef, Strict
from framecraft.media import atomic_write_json, probe, sha256_file, sha256_json
from framecraft.publish.receipts import state_dir
from framecraft.schema.provenance import reported

from .stock import Clip


class SourceError(BackendError):
    """The plugin did not deliver a usable clip."""


class Download(Strict):
    """What a plugin hands over."""
    path: Path  # inside the folder it was given
    source_url: str = ""
    creator: str = ""
    license_id: str = ""
    license_url: str = ""
    attribution: str = ""
    caveat: str = ""
    commercial_use: Literal["allowed", "forbidden", "unknown"] = "unknown"  # "allowed" is recorded as unknown


class MediaSource(ABC):
    name: str

    @abstractmethod
    def fetch(self, ref: str, folder: Path) -> Download:
        """Put one film file into the folder. ref comes from the brief as it is: check it. Raise BackendError with a message for the user."""


SOURCES: dict[str, type[MediaSource]] = {}


class Fetch(Strict):
    """The clip of a shot, from a plugin."""
    plugin: str
    ref: str = Field(min_length=1, max_length=2000, pattern=r"^[^-\s\x00-\x1f\x7f][^\x00-\x1f\x7f]*$")  # no leading "-": a plugin may start a program with it
    in_s: float = Field(default=0, ge=0, allow_inf_nan=False)  # start inside the clip

    @model_validator(mode="after")
    def _known(self):
        plugins.load()
        if self.plugin not in SOURCES:
            raise ValueError(f"unknown source plugin {self.plugin}; installed: {', '.join(SOURCES) or 'none'}")
        return self


def fetch(want: Fetch) -> Clip:
    """The clip and its rights. A finished download is kept in the folder sources of FRAMECRAFT_STATE_DIR and used again."""
    folder = state_dir() / "sources" / want.plugin / sha256_json(want.ref)[:32]
    mark = folder / "source.json"
    got = _kept(mark)
    if not got:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            got = SOURCES[want.plugin]().fetch(want.ref, folder)
        except BackendError as e:
            raise SourceError(f"{want.plugin}: {e}") from e
        except (Exception, SystemExit) as e:  # somebody else's code; its text may hold a secret
            raise SourceError(f"{want.plugin}: failed with {type(e).__name__}") from e
        if not isinstance(got, Download):
            raise SourceError(f"{want.plugin}: did not return a Download")
        path = got.path.resolve()
        if not path.is_file() or not path.is_relative_to(folder.resolve()):
            raise SourceError(f"{want.plugin}: did not put the clip into its folder")
        try:
            probe(path)
        except (RuntimeError, ValueError):
            raise SourceError(f"{want.plugin}: the clip cannot be decoded") from None
        got = got.model_copy(update={"path": path})
        atomic_write_json(mark, {"sha256": sha256_file(path), "download": got.model_dump(mode="json")})
    claim = f'The plugin {want.plugin} reported commercial use "allowed". That is not a declaration, so it counts as unknown.' if got.commercial_use == "allowed" else ""
    rights = got.model_dump(include={"source_url", "creator", "license_id", "license_url", "attribution"}) | {"commercial_use": reported(got.commercial_use)}
    return Clip(source=SourceRef(path=got.path, in_s=want.in_s), provider=want.plugin, rights=rights, caveat=" ".join(x for x in (got.caveat, claim) if x))


def _kept(mark: Path) -> Download | None:
    try:
        d = json.loads(mark.read_text(encoding="utf-8"))
        got = Download.model_validate(d["download"])
        return got if sha256_file(got.path) == d["sha256"] else None
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return None  # not there, or damaged
