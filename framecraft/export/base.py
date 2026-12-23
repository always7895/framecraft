"""What an editing program can take over from a timeline, and the interface of an exporter. Everything is counted in whole frames of the film."""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator

from framecraft.backends.base import Strict

# XML 1.0 cannot hold these characters, not even escaped, and OpenTimelineIO refuses half a surrogate pair
UNSAFE = re.compile("[^\t\n\r\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]")
Name = Annotated[str, AfterValidator(lambda s: UNSAFE.sub("", s))]


class Media(Strict):
    """One file. url is relative to the folder of the export and percent-encoded, or a file: URL when absolute paths were asked for."""
    name: Name
    url: str
    frames: int
    width: int = 0     # picture
    height: int = 0
    channels: int = 0  # sound


class Shot(Strict):
    """frames of media, from trim on, stand at first in the film. The shots follow each other without a gap."""
    id: Name
    first: int
    frames: int
    trim: int
    media: Media


class Stem(Strict):
    """One sound track, as long as the film."""
    role: Literal["voiceover", "bed", "foley"]
    media: Media


class Edit(Strict):
    name: Name
    fps: int
    width: int
    height: int
    total_frames: int
    shots: tuple[Shot, ...]
    stems: tuple[Stem, ...] = ()
    subtitles: str = ""  # name of the .srt next to the export


class Exporter(ABC):
    name: str

    @abstractmethod
    def write(self, edit: Edit, folder: Path) -> str:
        """Write into the folder and return the name of the file or folder that the editing program opens."""

    def lost(self, edit: Edit) -> list[dict[str, str]]:
        """{"feature", "detail"} of everything in this Edit that the format cannot hold. What an Edit does not hold is listed for every format."""
        return []

    def cropped(self, edit: Edit) -> list[str]:
        """Shots whose picture has another shape than the film. FrameCraft fills the frame and crops."""
        return [s.id for s in edit.shots if s.media.width * edit.height != s.media.height * edit.width]
