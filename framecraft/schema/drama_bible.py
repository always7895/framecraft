"""Three-level spec for short dramas and brand films: SeriesBible > EpisodeSpec > ShotSpec.

Structure (frame coverage, references, continuity ids) is enforced by the types. Taste and compliance limits come from a YAML suite
and are reported by check_series(), so each brand can plug in its own file.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from framecraft.backends.base import SAFE_ID, Quiet, SourceRef, Strict
from framecraft.backends.registry import SOURCE, known
from framecraft.qa.declarative_eval import Suite


class Character(Quiet):
    id: str = Field(pattern=SAFE_ID)
    name: str = Field(min_length=1)
    look: str = Field(min_length=1)  # wardrobe, hair, age: repeated in every prompt for continuity
    voice: str = ""
    reference_image: SourceRef | None = None
    style_anchor: SourceRef | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({"reference_image", "style_anchor"})

    def asset_ids(self) -> dict[str, str]:
        """Asset IDs for optional character reference_image and style_anchor in provenance.json."""
        out: dict[str, str] = {}
        if self.reference_image:
            out["reference_image"] = self.reference_image.asset_id or f"char-{self.id}-ref"
        if self.style_anchor:
            out["style_anchor"] = self.style_anchor.asset_id or f"char-{self.id}-style"
        return out


class Product(Strict):
    id: str = Field(pattern=SAFE_ID)
    name: str = Field(min_length=1)
    approved_text: tuple[str, ...] = ()  # wording that may appear on screen


class DialogueLine(Strict):
    character: str
    text: str = Field(min_length=1)
    on_screen: bool = True  # the speaker's mouth is visible, so lip sync is required


class ShotSpec(Strict):
    id: str = Field(pattern=SAFE_ID)
    first: int = Field(ge=0)
    last: int = Field(ge=0)  # inclusive
    backend: str  # a name from framecraft.backends.registry, or "source" for a finished clip
    scene: str = Field(min_length=1)
    picture: str = Field(min_length=1)
    cause: str = Field(min_length=1)  # what physically drives the motion
    characters: tuple[str, ...] = ()
    product: str | None = None
    dialogue: tuple[DialogueLine, ...] = ()
    card: str = ""

    @field_validator("backend")
    @classmethod
    def _backend(cls, v):
        return known(v, SOURCE)

    @property
    def frames(self) -> int:
        return self.last - self.first + 1

    @model_validator(mode="after")
    def _check(self):
        if self.last < self.first:
            raise ValueError(f"{self.id} ends before it starts")
        if bad := [d.character for d in self.dialogue if d.on_screen and d.character not in self.characters]:
            raise ValueError(f"{self.id}: on-screen speakers {bad} are not in the shot")
        return self


class EpisodeSpec(Strict):
    id: str = Field(pattern=SAFE_ID)
    title: str = Field(min_length=1)
    total_frames: int = Field(ge=1)
    shots: tuple[ShotSpec, ...] = Field(min_length=1)
    description: str = ""

    @model_validator(mode="after")
    def _cover(self):
        at = 0
        for s in self.shots:
            if s.first != at:
                raise ValueError(f"{s.id} starts at {s.first}, expected {at}")
            at = s.last + 1
        if at != self.total_frames:
            raise ValueError(f"shots cover {at} frames, episode declares {self.total_frames}")
        if len({s.id for s in self.shots}) != len(self.shots):
            raise ValueError("duplicate shot id")
        return self

    def copy_texts(self) -> Iterator[tuple[str, str]]:
        """Everything the audience can read or hear."""
        yield "title", self.title
        if self.description:
            yield "description", self.description
        for s in self.shots:
            if s.card:
                yield f"{s.id} card", s.card
            for i, d in enumerate(s.dialogue):
                yield f"{s.id} line {i + 1}", d.text


class SeriesBible(Quiet):
    title: str = Field(min_length=1)
    fps: int = Field(default=24, ge=1, le=60)
    characters: tuple[Character, ...] = ()
    products: tuple[Product, ...] = ()
    scenes: dict[str, str]  # id: light, props and layout that stay fixed between shots
    episodes: tuple[EpisodeSpec, ...] = Field(min_length=1)
    style_anchor: SourceRef | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({"style_anchor"})

    @model_validator(mode="after")
    def _refs(self):
        chars, prods = {c.id for c in self.characters}, {p.id for p in self.products}
        for what, xs, unique in (("character", self.characters, chars), ("product", self.products, prods), ("episode", self.episodes, {e.id for e in self.episodes})):
            if len(unique) != len(xs):
                raise ValueError(f"duplicate {what} id")
        for e in self.episodes:
            for s in e.shots:
                where = f"{e.id}/{s.id}"
                if s.scene not in self.scenes:
                    raise ValueError(f"{where}: unknown scene {s.scene}")
                if bad := ({*s.characters, *(d.character for d in s.dialogue)} - chars):
                    raise ValueError(f"{where}: unknown characters {sorted(bad)}")
                if s.product is not None and s.product not in prods:
                    raise ValueError(f"{where}: unknown product {s.product}")
        return self

    def prompt(self, episode: str, shot: str) -> str:
        """Shot prompt with the fixed scene and character descriptions, so every shot repeats the same continuity text."""
        s = next(s for e in self.episodes if e.id == episode for s in e.shots if s.id == shot)
        looks = [f"{c.name}: {c.look}" for c in self.characters if c.id in s.characters]
        return " ".join(x.rstrip(". ") + "." for x in [s.picture, f"Motion: {s.cause}", f"Setting: {self.scenes[s.scene]}", *looks])


class Finding(Strict):
    where: str
    rule: str
    detail: str
    severity: Literal["error", "warning"] = "error"


def check_series(series: SeriesBible, suite: Suite) -> list[Finding]:
    """Compliance findings against a pluggable YAML suite. Empty means nothing matched, not that the film is approved."""
    lim, out = suite.limits, []
    severity = {r.id: r.severity for r in suite.rules}
    approved = {p.id: p.approved_text for p in series.products}
    for e in series.episodes:
        for where, text in e.copy_texts():
            out += [Finding(where=f"{e.id} {where}", rule=r, detail=hit, severity=severity[r]) for r, hit in suite.findings(text).items()]
        for s in e.shots:
            where = f"{e.id} {s.id}"
            if s.frames < lim.min_shot_frames:
                out.append(Finding(where=where, rule="MIN_SHOT", detail=f"{s.frames} frames, minimum {lim.min_shot_frames}"))
            if s.first % lim.frame_grid:
                out.append(Finding(where=where, rule="FRAME_GRID", detail=f"starts at {s.first}, grid {lim.frame_grid}"))
            if s.product and s.card and approved[s.product] and s.card not in approved[s.product]:
                out.append(Finding(where=where, rule="CARD_TEXT", detail=f"{s.card!r} is not approved wording"))
        shots = [s for s in e.shots if s.product]
        share = sum(s.frames for s in shots) / e.total_frames
        if share > lim.max_product_share:
            out.append(Finding(where=e.id, rule="PRODUCT_SHARE", detail=f"{share:.0%}, maximum {lim.max_product_share:.0%}"))
        if lim.first_product_by_s and (not shots or shots[0].first > lim.first_product_by_s * series.fps):
            out.append(Finding(where=e.id, rule="FIRST_PRODUCT", detail=f"no product within {lim.first_product_by_s:g} s"))
    return out
