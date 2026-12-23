"""OpenTimelineIO (.otio), for Premiere Pro and DaVinci Resolve. Plain JSON after the published schemas, so the opentimelineio package is not needed."""
from __future__ import annotations

from pathlib import Path

from framecraft.media import atomic_write_json

from .base import Edit, Exporter, Media


def _range(first: int, frames: int, fps: int) -> dict:
    def at(value: int) -> dict:
        return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(fps), "value": float(value)}
    return {"OTIO_SCHEMA": "TimeRange.1", "start_time": at(first), "duration": at(frames)}


def _item(schema: str, name: str, **fields) -> dict:
    return {"OTIO_SCHEMA": schema, "metadata": {}, "name": name, "source_range": None, "effects": [], "markers": [], "enabled": True, **fields}


def _clip(name: str, media: Media, first: int, frames: int, fps: int) -> dict:
    return _item("Clip.1", name, source_range=_range(first, frames, fps), media_reference={
        "OTIO_SCHEMA": "ExternalReference.1", "metadata": {}, "name": media.name, "available_range": _range(0, media.frames, fps), "available_image_bounds": None,
        "target_url": media.url})


def timeline(edit: Edit) -> dict:
    tracks = [_item("Track.1", "picture", kind="Video", children=[_clip(s.id, s.media, s.trim, s.frames, edit.fps) for s in edit.shots])]
    tracks += [_item("Track.1", s.role, kind="Audio", children=[_clip(s.role, s.media, 0, edit.total_frames, edit.fps)]) for s in edit.stems]
    return {"OTIO_SCHEMA": "Timeline.1", "metadata": {}, "name": edit.name, "global_start_time": None, "tracks": _item("Stack.1", "tracks", children=tracks)}


class OtioExporter(Exporter):
    name = "otio"

    def write(self, edit: Edit, folder: Path) -> str:
        atomic_write_json(folder / (file := f"{edit.name}.otio"), timeline(edit))
        return file

    def lost(self, edit: Edit) -> list[dict[str, str]]:
        # OTIO has no picture size, so not even clips of the right shape say which size the sequence needs
        out = [{"feature": "picture size", "detail": f"create the sequence as {edit.width}x{edit.height}"}]
        return out + ([{"feature": "fill and crop", "detail": f"set these clips to fill the frame: {', '.join(bad)}"}] if (bad := self.cropped(edit)) else [])
