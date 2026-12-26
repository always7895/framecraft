"""When every shot starts and ends, decided before any engine is chosen. Engines, sound, cuts and narration all read this one answer."""
from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import model_validator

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

    @model_validator(mode="after")
    def _check_span(self):
        if self.start_s < 0 or self.end_s <= self.start_s:
            raise ValueError(f"voice {self.id}: invalid non-positive span [{self.start_s}, {self.end_s}]")
        return self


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
    Supports J-Cut (pre_lap_s) and L-Cut (tail_over_s) audio offsets across cut boundaries while strictly
    clamping adjacent VoiceTime spans to never overlap and stay inside [0, total_s].
    """
    entries: list[tuple[str, float, float, float, float]] = []  # (id, base_a, base_b, pre_lap_s, tail_over_s)
    spans = {s.id: (s.first / brief.fps, (s.last + 1) / brief.fps) for s in shots}
    end = (shots[-1].last + 1) / brief.fps
    by_shot: dict[str, list] = {}
    for s in brief.voiceover.segments if brief.voiceover else ():
        pre = float(getattr(s, "pre_lap_s", 0.0) or 0.0)
        tail = float(getattr(s, "tail_over_s", 0.0) or 0.0)
        if s.shot_id is None:
            a, b = s.start_s, s.end_s
            if b > end + 1e-6:
                raise ValueError(f"narration {s.id} ends at {b:g} s, film {variant} at {end:g} s")
            entries.append((s.id, a, b, pre, tail))
        elif s.shot_id in spans:
            by_shot.setdefault(s.shot_id, []).append(s)

    gap = max(0.12, 2.0 / brief.fps)
    for shot_id, group in by_shot.items():
        shot_a, shot_b = spans[shot_id]
        if shot_b > end + 1e-6:
            raise ValueError(f"narration {group[-1].id} ends at {shot_b:g} s, film {variant} at {end:g} s")
        if len(group) == 1:
            seg = group[0]
            entries.append((seg.id, shot_a, shot_b, float(getattr(seg, "pre_lap_s", 0.0) or 0.0), float(getattr(seg, "tail_over_s", 0.0) or 0.0)))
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
            entries.append((seg.id, cur, seg_end, float(getattr(seg, "pre_lap_s", 0.0) or 0.0), float(getattr(seg, "tail_over_s", 0.0) or 0.0)))
            cur = seg_end + gap

    entries.sort(key=lambda x: (x[1], x[2]))
    for a, b in zip(entries, entries[1:]):
        if b[1] < a[2] - 1e-6:
            raise ValueError(f"narration {a[0]} and {b[0]} overlap in film {variant}")

    if not any(pre > 0.0 or tail > 0.0 for _, _, _, pre, tail in entries):
        return tuple(VoiceTime(id=sid, start_s=a, end_s=b) for sid, a, b, _, _ in entries)

    starts = [max(0.0, a - pre) for _, a, _, pre, _ in entries]
    ends = [min(end, b + tail) for _, _, b, _, tail in entries]
    min_durs = [min(0.1, (b - a) * 0.5) for _, a, b, _, _ in entries]
    # Backward pass: compute the tightest feasible upper bound on each segment's start_s so that
    # every remaining segment i..n-1 is guaranteed >= min_durs[j] without ever inverting a span.
    n = len(entries)
    max_start = [0.0] * n
    max_start[n - 1] = ends[n - 1] - min_durs[n - 1]
    for j in range(n - 2, -1, -1):
        max_end_j = min(ends[j], max_start[j + 1])
        max_start[j] = max_end_j - min_durs[j]
    for i in range(1, n):
        prev_tail = entries[i - 1][4]
        cur_pre = entries[i][3]
        if ends[i - 1] > starts[i]:
            lo = starts[i - 1] + min_durs[i - 1]
            hi = min(ends[i] - min_durs[i], max_start[i])
            if cur_pre > 0.0 and prev_tail == 0.0:
                target = starts[i]
            elif prev_tail > 0.0 and cur_pre == 0.0:
                target = ends[i - 1]
            else:
                target = (ends[i - 1] + starts[i]) * 0.5
            cut = min(hi, max(lo, target))
            ends[i - 1] = cut
            starts[i] = cut

    out = [
        VoiceTime(id=sid, start_s=max(0.0, min(a, end)), end_s=max(0.0, min(b, end)))
        for (sid, _, _, _, _), a, b in zip(entries, starts, ends)
    ]
    for a, b in zip(out, out[1:]):
        if b.start_s < a.end_s - 1e-6:
            raise ValueError(f"narration {a.id} and {b.id} overlap in film {variant}")
    return tuple(out)
