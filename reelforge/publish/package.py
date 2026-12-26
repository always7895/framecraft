"""Build one upload package for several platforms and, when approved, send it."""
from __future__ import annotations

import shutil
from pathlib import Path

from reelforge.media import atomic_write_json, decode, probe, sha256_file, write_image
from reelforge.schema.provenance import Provenance

from .base import Meta, PublishResult, facts
from .platforms import all_platforms, pick


class FilmChangedError(ValueError):
    """The file is not the one that was approved."""


def film_variant(p: Provenance, sha256: str) -> str:
    """Autopilot names its films film-A and film-B."""
    film = p.film(sha256)
    return film.asset_id.removeprefix("film-") if film else ""


def publish_all(video, meta: Meta, out, platforms: str | list[str] = "all", *, dry_run: bool | None = None, approve_publish: bool = False,
                publishers: dict | None = None, provenance: Provenance | None = None, rights_confirmed: bool = False, brief_id: str = "", variant: str = "",
                force_republish: bool = False, expected_sha256: str = "") -> list[PublishResult]:
    """OUT/video.mp4 and cover.jpg are shared; OUT/<platform>/ holds post.json, post.md and precheck.json. Receipts are kept per user, see receipts.py.

    One platform that fails does not stop the others. publishers replaces classes, for tests or your own adapters.
    expected_sha256: of the film that was approved; for any other file FilmChangedError is raised before a platform is asked anything."""
    video, out, names = Path(video), Path(out), pick(platforms)
    f = facts(video)
    out.mkdir(parents=True, exist_ok=True)
    film = out / "video.mp4"
    if film.resolve() != video.resolve():
        shutil.copyfile(video, film)
    f["bytes"], f["sha256"] = film.stat().st_size, sha256_file(film)  # what is sent, whatever happens to the source meanwhile
    if expected_sha256 and f["sha256"] != expected_sha256:
        raise FilmChangedError(f"{video.name} is not the film that was approved")
    index = min(round(meta.cover_s * f["fps"]), f["frames"] - 1)
    if meta.cover_mode == "smart":
        try:
            from reelforge.post.cover_picker import pick as pick_covers
            chosen, _ = pick_covers(film, probe(film), count=1)
            if chosen:
                index = min(int(chosen[0]["frame"]), f["frames"] - 1)
        except (ValueError, RuntimeError, OSError):
            pass
    write_image(out / "cover.jpg", next(iter(decode(film, f["width"], f["height"], start=index, count=1))))
    pool = publishers or all_platforms()
    results = [pool[n]().publish(film, meta, out / n, f=f, dry_run=dry_run, approve_publish=approve_publish, provenance=provenance,
                                 rights_confirmed=rights_confirmed, brief_id=brief_id or (provenance.brief_id if provenance else ""),
                                 variant=variant or (film_variant(provenance, f["sha256"]) if provenance else ""),
                                 force_republish=force_republish) for n in names]
    atomic_write_json(out / "manifest.json", {"video": {"file": "video.mp4", "sha256": f["sha256"]},
                                              "cover": {"file": "cover.jpg", "sha256": sha256_file(out / "cover.jpg"), "frame": index},
                                              "results": [r.model_dump() for r in results]})
    return results
