"""When every shot starts and ends, decided before any engine is chosen. Engines, sound, cuts and narration all read this one answer."""
from __future__ import annotations

from typing import TYPE_CHECKING

from reelforge.audio.words import speech_seconds
from reelforge.backends.base import Strict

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
    """Segments of this film: those tied to one of its shots, and those with their own times.

    Multiple segments sharing one shot_id are allowed in declared order and partitioned proportionally
    by speech_seconds(s.text, s.speed) with gap = max(0.12, 2 / fps) between adjacent lines.
    """
    out: list[VoiceTime] = []
    spans = {s.id: (s.first / brief.fps, (s.last + 1) / brief.fps) for s in shots}
    end = (shots[-1].last + 1) / brief.fps
    by_shot: dict[str, list] = {}
    for s in brief.voiceover.segments if brief.voiceover else ():
        if s.shot_id is None:
            a, b = s.start_s, s.end_s
            if b > end + 1e-6:
                raise ValueError(f"narration {s.id} ends at {b:g} s, film {variant} at {end:g} s")
            out.append(VoiceTime(id=s.id, start_s=a, end_s=b))
        elif s.shot_id in spans:
            by_shot.setdefault(s.shot_id, []).append(s)

    gap = max(0.12, 2.0 / brief.fps)
    for shot_id, group in by_shot.items():
        shot_a, shot_b = spans[shot_id]
        if shot_b > end + 1e-6:
            raise ValueError(f"narration {group[-1].id} ends at {shot_b:g} s, film {variant} at {end:g} s")
        if len(group) == 1:
            out.append(VoiceTime(id=group[0].id, start_s=shot_a, end_s=shot_b))
            continue
        k = len(group)
        shot_dur = shot_b - shot_a
        avail = shot_dur - gap * (k - 1)
        if avail <= 0:
            raise ValueError(
                f"shot {shot_id} ({shot_dur:.2f} s) is too short for {k} narration segments "
                f"with {gap:.2f} s gaps in film {variant}"
            )
        weights = [max(1e-3, speech_seconds(seg.text, seg.speed)) for seg in group]
        total_w = sum(weights)
        cur = shot_a
        for i, (seg, w) in enumerate(zip(group, weights)):
            seg_end = shot_b if i == k - 1 else cur + avail * (w / total_w)
            out.append(VoiceTime(id=seg.id, start_s=cur, end_s=seg_end))
            cur = seg_end + gap

    out.sort(key=lambda x: x.start_s)
    for a, b in zip(out, out[1:]):
        if b.start_s < a.end_s - 1e-6:
            raise ValueError(f"narration {a.id} and {b.id} overlap in film {variant}")
    return tuple(out)
