"""provenance.json: where every asset of a film comes from, and whether it may be used commercially.

The licence fields are what the engine list or the person who wrote the brief declared. ReelForge does not verify a licence.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from reelforge.backends.base import SAFE_ID, SHA256, Quiet, Strict, Versioned

IntendedUse = Literal["commercial", "noncommercial"]


def reported(use: str) -> Literal["forbidden", "unknown"]:
    """What a source plugin says about a licence can close a door and never open one: only the person who wrote the brief can say "allowed"."""
    return "forbidden" if use == "forbidden" else "unknown"


class Rights(Strict):
    """What a person can declare about an asset."""
    asset_id: str = Field(pattern=SAFE_ID)
    source_url: str = ""
    creator: str = ""
    license_id: str = ""   # SPDX id or a short name
    license_url: str = ""
    commercial_use: Literal["allowed", "forbidden", "unknown"] = "unknown"
    attribution: str = ""


class Asset(Quiet, Rights):
    sha256: str = Field(pattern=SHA256)
    role: Literal["film", "clip", "keyframe", "audio", "model3d"]
    origin: Literal["generated", "synthesized", "provided", "assembled"]
    provider: str = ""     # engine name, or empty for a file somebody provided
    retrieved_at: str = ""  # UTC, ISO 8601: when the file was made or received
    model: str = ""
    workflow_sha256: str = ""
    caveat: str = ""       # what the licence does not cover, for stock footage
    parents: tuple[str, ...] = ()
    motion_evidence: str = ""  # "synthetic": the motion was computed over a still picture, such as a slow push-in. Empty: nothing is claimed
    consent_recorded: bool | None = None  # explicit biometric consent audit flag for voice cloning or face lip-sync
    NEW: ClassVar[frozenset[str]] = frozenset({"caveat", "motion_evidence", "consent_recorded"})


class Provenance(Versioned):
    brief_id: str = ""
    intended_use: IntendedUse = "commercial"
    assets: tuple[Asset, ...] = ()

    @model_validator(mode="after")
    def _refs(self):
        ids = [a.asset_id for a in self.assets]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate asset_id")
        if bad := {p for a in self.assets for p in a.parents} - set(ids):
            raise ValueError(f"unknown parents {sorted(bad)}")
        return self

    def film(self, sha256: str) -> Asset | None:
        return next((a for a in self.assets if a.sha256 == sha256 and a.role == "film"), None)

    def closure(self, asset_ids: Iterable[str]) -> list[Asset]:
        """The assets and everything they were made from."""
        by_id, todo, seen = {a.asset_id: a for a in self.assets}, list(asset_ids), {}
        while todo:
            if (k := todo.pop()) not in seen:
                seen[k] = by_id[k]
                todo += by_id[k].parents
        return [seen[k] for k in sorted(seen)]

    def problems(self, sha256: str) -> list[str]:
        """Why this film may not be published. Empty for a noncommercial film whose file is listed."""
        film = self.film(sha256)
        if film is None:
            return ["this film is not listed in provenance.json"]
        if self.intended_use == "noncommercial":
            return []
        return [f"{a.asset_id}: commercial use {a.commercial_use}" for a in self.closure([film.asset_id]) if a.commercial_use != "allowed"]


def combined(parts: Iterable[Asset]) -> Literal["allowed", "forbidden", "unknown"]:
    """The strictest answer of the parts."""
    uses = {a.commercial_use for a in parts}
    return "forbidden" if "forbidden" in uses else "unknown" if "unknown" in uses else "allowed"
