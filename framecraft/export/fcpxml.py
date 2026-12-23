"""FCPXML 1.10, for Final Cut Pro and DaVinci Resolve. Structure and attributes follow Apple's DTD of that version.

The shots are the main storyline. The sound tracks hang on the first shot, in lanes below it, each with a role of its own.
"""
from __future__ import annotations

from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

from framecraft.media import atomic_write_text

from .base import Edit, Exporter, Media

ROLES = {"voiceover": "dialogue", "bed": "music", "foley": "effects"}
RATES = (24, 25, 30, 50, 60)  # whole frame rates that Final Cut Pro has


def document(edit: Edit) -> str:
    def time(frames: int) -> str:
        t = Fraction(frames, edit.fps)
        return f"{t.numerator}/{t.denominator}s" if t.denominator > 1 else f"{t.numerator}s"

    def add(parent: ET.Element, tag: str, **fields) -> ET.Element:
        return ET.SubElement(parent, tag, {k: str(v) for k, v in fields.items()})

    root = ET.Element("fcpxml", version="1.10")
    resources = add(root, "resources")
    formats: dict[tuple[int, int], str] = {}
    assets: dict[str, str] = {}

    def new() -> str:
        return f"r{len(formats) + len(assets) + 1}"

    def form(width: int, height: int) -> str:
        if (width, height) not in formats:
            formats[width, height] = add(resources, "format", id=new(), frameDuration=time(1), width=width, height=height, colorSpace="1-1-1 (Rec. 709)").get("id")
        return formats[width, height]

    def asset(m: Media) -> str:
        if m.url not in assets:
            kind = {"hasVideo": 1, "format": form(m.width, m.height), "videoSources": 1} if m.width else \
                {"hasAudio": 1, "audioSources": 1, "audioChannels": m.channels, "audioRate": 48000}
            a = add(resources, "asset", id=new(), name=m.name, start="0s", duration=time(m.frames), **kind)
            add(a, "media-rep", kind="original-media", src=m.url)
            assets[m.url] = a.get("id")
        return assets[m.url]

    film = form(edit.width, edit.height)
    event = add(add(root, "library"), "event", name="FrameCraft")
    sequence = add(add(event, "project", name=edit.name), "sequence", format=film, duration=time(edit.total_frames), tcStart="0s", tcFormat="NDF",
                   audioLayout="stereo", audioRate="48k")
    spine = add(sequence, "spine")
    for i, s in enumerate(edit.shots):
        clip = add(spine, "asset-clip", ref=asset(s.media), name=s.id, offset=time(s.first), start=time(s.trim), duration=time(s.frames),
                   format=form(s.media.width, s.media.height), tcFormat="NDF", srcEnable="video")
        add(clip, "adjust-conform", type="fill")
        for lane, stem in enumerate(edit.stems if i == 0 else (), 1):
            add(clip, "asset-clip", ref=asset(stem.media), name=stem.role, lane=-lane, offset=time(s.trim), start="0s", duration=time(edit.total_frames), srcEnable="audio",
                audioRole=ROLES[stem.role])
    ET.indent(root)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{ET.tostring(root, encoding="unicode")}\n'


class FcpxmlExporter(Exporter):
    name = "fcpxml"

    def write(self, edit: Edit, folder: Path) -> str:
        atomic_write_text(folder / (file := f"{edit.name}.fcpxml"), document(edit))
        return file

    def lost(self, edit: Edit) -> list[dict[str, str]]:
        return [] if edit.fps in RATES else [{"feature": "frame rate", "detail": f"Final Cut Pro has no {edit.fps} fps; it takes {', '.join(map(str, RATES))}"}]
