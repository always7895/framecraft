"""Plugins of other packages, found through entry points. Five groups, described in docs/PLUGINS.md:

  framecraft.backends     an instance of framecraft.backends.registry.Backend whose cls is your RenderBackend class
  framecraft.tts          a TTSProvider class that needs no arguments
  framecraft.publishers   a SocialPublisher class
  framecraft.sources      a MediaSource class; what it says about a licence never clears a film
  framecraft.exporters    an Exporter class

The name of the entry point is the name in briefs and has to equal the attribute name of the class. A plugin never replaces something that exists:
a name that is taken, or that two packages want, is reported and left out. Loading a plugin runs its code, so install only what you trust.
"""
from __future__ import annotations

import inspect
import re
import threading
from collections import Counter
from dataclasses import dataclass
from importlib import metadata
from typing import Literal

from framecraft.backends.base import SAFE_ID

GROUPS = ("framecraft.backends", "framecraft.tts", "framecraft.publishers", "framecraft.sources", "framecraft.exporters")


@dataclass(frozen=True)
class Plugin:
    group: str
    name: str
    package: str
    status: Literal["ok", "conflict", "error"]
    detail: str = ""


_lock = threading.RLock()
_found: list[Plugin] | None = None


def load() -> list[Plugin]:
    """Register all plugins, once per process. Never raises because of a plugin."""
    global _found
    with _lock:
        if _found is None:
            _found = []  # set first: a plugin may use FrameCraft while it is imported
            for group in GROUPS:
                _found += _register(group)
        return _found


def _table(group: str) -> tuple[dict, set[str], type]:
    """(registry, reserved names, base class)"""
    if group == "framecraft.backends":
        from framecraft.backends.base import RenderBackend
        from framecraft.backends.registry import BACKENDS, SOURCE
        return BACKENDS, {"auto", SOURCE}, RenderBackend
    if group == "framecraft.tts":
        from framecraft.audio.tts import PROVIDERS, TTSProvider
        return PROVIDERS, {"auto", "prerecorded"}, TTSProvider
    if group == "framecraft.sources":
        from framecraft.sources.base import SOURCES, MediaSource
        return SOURCES, {"source", "pexels", "pixabay"}, MediaSource
    if group == "framecraft.exporters":
        from framecraft.export.base import Exporter
        from framecraft.export.bundle import EXPORTERS
        return EXPORTERS, set(), Exporter
    from framecraft.publish.base import SocialPublisher
    from framecraft.publish.platforms import PLATFORMS
    return PLATFORMS, {"all"}, SocialPublisher


def _register(group: str) -> list[Plugin]:
    points = sorted(metadata.entry_points(group=group), key=lambda e: (e.name, e.value))
    if not points:
        return []
    table, reserved, base = _table(group)
    taken, count, out = {*table, *reserved}, Counter(e.name for e in points), []
    for e in points:
        package = f"{e.dist.name} {e.dist.version}" if e.dist else "unknown package"
        if e.name in taken:
            out.append(Plugin(group, e.name, package, "conflict", "the name belongs to FrameCraft; the plugin is not used"))
        elif count[e.name] > 1:
            out.append(Plugin(group, e.name, package, "conflict", "several packages use this name; none of them is used"))
        else:
            try:
                value = e.load()
                detail = _problem(e.name, value, group, base)
            except (Exception, SystemExit) as x:  # somebody else's code can raise anything
                detail = f"does not load: {type(x).__name__}"
            if not detail:
                table[e.name] = value
            out.append(Plugin(group, e.name, package, "error" if detail else "ok", detail))
    return out


def _problem(name: str, value, group: str, base: type) -> str:
    if not re.fullmatch(SAFE_ID, name):
        return "the name may hold only letters, digits, - and _"
    cls = value
    if group == "framecraft.backends":
        from framecraft.backends.registry import Backend
        if not isinstance(value, Backend):
            return "is not a framecraft.backends.registry.Backend"
        cls = value.cls
    if not isinstance(cls, type) or not issubclass(cls, base):
        return f"has no {base.__name__} class"
    if inspect.isabstract(cls):
        return f"does not implement {', '.join(sorted(cls.__abstractmethods__))}"
    return "" if getattr(cls, "name", None) == name else f"the class calls itself {getattr(cls, 'name', None)!r}"
