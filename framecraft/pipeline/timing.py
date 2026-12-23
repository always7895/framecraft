"""When every shot starts and ends, decided before any engine is chosen. Engines, sound, cuts and narration all read this one answer."""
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


class VoiceTime(Strict):
    """The room a segment of narration has. Its sound may be shorter, never longer."""
    id: str
    start_s: float
    end_s: float


class Timing(Strict):
    fps: int
    shots: tuple[ShotTime, ...]
    voice: tuple[VoiceTime, ...] = ()  # in the order of the film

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
        out[v] = Timing(fps=brief.fps, shots=tuple(shots), voice=_voice(brief, v, shots))
    return out


def _voice(brief: Brief, variant: str, shots: list[ShotTime]) -> tuple[VoiceTime, ...]:
    """Segments of this film: those tied to one of its shots, and those with their own times."""
    out, spans, end = [], {s.id: (s.first / brief.fps, (s.last + 1) / brief.fps) for s in shots}, (shots[-1].last + 1) / brief.fps
    for s in brief.voiceover.segments if brief.voiceover else ():
        if s.shot_id is None or s.shot_id in spans:
            a, b = spans[s.shot_id] if s.shot_id else (s.start_s, s.end_s)
            if b > end + 1e-6:
                raise ValueError(f"narration {s.id} ends at {b:g} s, film {variant} at {end:g} s")
            out.append(VoiceTime(id=s.id, start_s=a, end_s=b))
    out.sort(key=lambda x: x.start_s)
    for a, b in zip(out, out[1:]):
        if b.start_s < a.end_s - 1e-6:
            raise ValueError(f"narration {a.id} and {b.id} overlap in film {variant}")
    return tuple(out)
