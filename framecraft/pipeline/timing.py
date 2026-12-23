"""When every shot starts and ends, decided before any engine is chosen. Engines, sound and cuts all read this one answer."""
from __future__ import annotations

from typing import TYPE_CHECKING

from framecraft.backends.base import Strict

if TYPE_CHECKING:
    from .autopilot import Brief


class ShotTime(Strict):
    id: str
    first: int  # film frames, inclusive
    last: int

    @property
    def frames(self) -> int:
        return self.last - self.first + 1


class Timing(Strict):
    fps: int
    shots: tuple[ShotTime, ...]

    @property
    def total_frames(self) -> int:
        return self.shots[-1].last + 1

    @property
    def starts(self) -> list[int]:
        return [s.first for s in self.shots]


def resolve_timing(brief: Brief, variants: str = "A") -> dict[str, Timing]:
    """One Timing per variant: its hook, then the shared shots."""
    out = {}
    for v in variants:
        at, shots = 0, []
        for s in (brief.hooks["AB".index(v)], *brief.shots):
            n = max(1, round(s.seconds * brief.fps))
            shots.append(ShotTime(id=s.id, first=at, last=at + n - 1))
            at += n
        out[v] = Timing(fps=brief.fps, shots=tuple(shots))
    return out
