"""Free disk space in the folders of autopilot. Without --apply it only lists what it would delete.

  reelforge clean out                                   look: path, size and category of everything older than 30 days
  reelforge clean out --days 7 --category cache         only one category; give --category again for more
  reelforge clean out --days 7 --category cache --apply delete

DIR is an output folder of autopilot, or the folder that holds several of them.

  runs       drafts with their report, and the report.json of a run that stopped before the last stage
  cache      shots that a free CPU engine drew, converted clips, score, mix and master; the next run makes them again
  temp       unfinished files of runs that were ended by force, never younger than a day
  downloads  stock footage and clips of source plugins in the state folder, shared by all your films. Only when you name it: getting them again needs
             the network, and may give other clips

Everything else stays, because the list says what may go and not what has to stay: every film_A.mp4 and film_B.mp4, the report of a film on HOLD,
publish_report_*.json, provenance.json, the package in publish/, receipts, brief.json, words, narration, shots you put there yourself or that a cloud or
GPU engine rendered, and every file that has the name of one in a brief in DIR. A brief somewhere else is not known here.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

from reelforge import plugins
from reelforge.backends.registry import BACKENDS
from reelforge.media import sha256_file
from reelforge.publish.receipts import state_dir

CATEGORIES = ("runs", "cache", "temp", "downloads")
DAY = 86400
SOUND = re.compile(r"(?:score|bed|bed_foley|mix|voiceover|master)_[AB]\.wav|master_[AB]\.made\.json")
# as Encoder, assemble(), atomic_write_text() and the download of fal_video name them
LEFTOVER = re.compile(r".+\.[0-9a-f]{8}\.(?:tmp|part\.mp4(?:\.log)?)|.+\.mp4\.(?:log|\d+\.part)")
STOCK = re.compile(r"(?:search-)?[0-9a-f]{32}\.(?:json|mp4)|[0-9a-f]{32}\.\d+\.part")


class Item(NamedTuple):
    category: str
    path: Path
    size: int


def _json(path: Path) -> dict:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _names(x: Any) -> Iterator[str]:
    """The last part of every text in a brief. A relative path depends on the folder somebody worked in, so names are compared and not paths."""
    if isinstance(x, str):
        yield re.split(r"[\\/]", x)[-1].casefold()
    elif isinstance(x, dict | list):
        for y in x.values() if isinstance(x, dict) else x:
            yield from _names(y)


def _own(folder: Path) -> bool:
    """A real folder. A symbolic link or a junction leads to files of somebody else."""
    return folder.is_dir() and folder.resolve() == folder.parent.resolve() / folder.name


def _files(folder: Path) -> list[Path]:
    """Plain files in this very folder, no links."""
    return sorted(p for p in folder.iterdir() if p.is_file() and not p.is_symlink())


def projects(root: Path) -> list[Path]:
    """Folders in which autopilot has worked: root itself and those in it."""
    here = [root, *sorted(p for p in root.iterdir() if _own(p))]
    return [p for p in here if (p / "brief.json").is_file() and any((p / f).is_file() for f in ("report.json", "draft_report.json", "storyboard.json"))]


# Each of these gives groups of files that go or stay together. The first one of a group tells its age.
def _runs(project: Path) -> Iterator[tuple[Path, ...]]:
    yield from ((p,) for p in _files(project) if re.fullmatch(r"draft_(?:[AB]\.mp4|report\.json)", p.name))
    report = _json(project / "report.json")
    stages = report.get("stages")
    # one that got as far as "publish" says what became of a finished film
    if report.get("status") in ("FAIL", "WAITING") and isinstance(stages, list) and stages and isinstance(stages[-1], dict) and stages[-1].get("name", "publish") != "publish":
        yield (project / "report.json",)


def _cache(project: Path) -> Iterator[tuple[Path, ...]]:
    yield from ((p,) for p in _files(project) if SOUND.fullmatch(p.name))
    ucache = project / "cache"
    if _own(ucache):
        yield from ((p,) for p in _files(ucache))
    clips = project / "clips"
    for p in _files(clips) if _own(clips) else ():
        if p.name.endswith(".fit.mp4"):
            mark = p.with_suffix(".json")
            if _json(mark).get("clip") == sha256_file(p):
                yield p, mark
        elif p.suffix == ".mp4":
            mark, job = p.with_suffix(".done.json"), p.with_suffix(".job.json")
            engine = BACKENDS.get(str(_json(job).get("engine")))
            if engine and engine.free and _json(mark).get("clip") == sha256_file(p):  # else it was paid for, took a GPU, or somebody put it there
                yield p, mark, job


def _temp(project: Path) -> Iterator[tuple[Path, ...]]:
    for folder in (project, project / "clips", project / "voice", project / "publish"):
        yield from ((p,) for p in (_files(folder) if folder == project or _own(folder) else ()) if LEFTOVER.fullmatch(p.name))


def _downloads() -> Iterator[tuple[Path, ...]]:
    stock, sources = state_dir() / "stock", state_dir() / "sources"
    yield from ((p,) for p in (_files(stock) if _own(stock) else ()) if STOCK.fullmatch(p.name))
    for mark in sorted(sources.glob("*/*/source.json")) if _own(sources) else ():
        if _own(mark.parent) and _own(mark.parent.parent):
            yield mark, *(p for p in _files(mark.parent) if p != mark)


def find(root: Path, categories=("runs", "cache", "temp"), days: float = 30, now: float | None = None) -> list[Item]:
    """What may be deleted. days: the least age, by the time a file was last written."""
    now = time.time() if now is None else now
    plugins.load()  # an engine of a plugin may be free too
    used = {n for p in [root, *(x for x in root.iterdir() if x.is_dir())] for n in _names(_json(p / "brief.json"))}
    groups = [("downloads", g) for g in _downloads()] if "downloads" in categories else []
    for project in projects(root):
        groups += [(c, g) for c, fn in (("runs", _runs), ("cache", _cache), ("temp", _temp)) if c in categories for g in fn(project)]
    out = []
    for c, group in groups:
        old = now - group[0].stat().st_mtime >= (max(days, 1) if c == "temp" else days) * DAY
        if old and not any(p.name.casefold() in used for p in group):
            out += [Item(c, p, p.stat().st_size) for p in group if p.is_file() and not p.is_symlink()]
    return out


def size(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge clean", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, metavar="DIR")
    ap.add_argument("--days", type=int, default=30, help="only files that were last written at least this many days ago; 30 when left out, 0 for all")
    ap.add_argument("--category", action="append", choices=CATEGORIES, help="runs, cache and temp when left out")
    ap.add_argument("--max-gb", type=float, default=None, help="prune oldest cache files until total cache size is at most this many GiB")
    ap.add_argument("--apply", action="store_true", help="delete; there is no way back")
    a = ap.parse_args(argv)
    if a.days < 0:
        ap.error("--days cannot be negative")
    if a.max_gb is not None and a.max_gb < 0:
        ap.error("--max-gb cannot be negative")
    if not a.folder.is_dir():
        print(f"error: no folder {a.folder}", file=sys.stderr)
        return 1
    try:
        items = find(a.folder, a.category or CATEGORIES[:3], a.days)
        if a.max_gb is not None:
            from reelforge.cache import enforce_max_gb
            extra_paths = set(enforce_max_gb(a.folder, a.max_gb, apply=False))
            have = {x.path for x in items}
            items += [Item("cache", p, p.stat().st_size) for p in sorted(extra_paths - have) if p.is_file()]
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    gone, failed = [], 0
    for x in items:
        if a.apply:
            try:
                x.path.unlink()
            except OSError as e:  # open in another program, such as a player
                print(f"error: kept {x.path}: {e.strerror}", file=sys.stderr)
                failed += 1
                continue
        gone.append(x)
        print(f"{x.category:<10}{size(x.size):>10}  {x.path}")
    total = f"{len(gone)} files, {size(sum(x.size for x in gone))}"
    print("Nothing to clean up." if not items else f"Deleted {total}." if a.apply else f"{total}. Nothing was deleted; add --apply to delete them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
