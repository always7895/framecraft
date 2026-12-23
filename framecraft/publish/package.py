"""Build one upload package for several platforms and, when approved, send it."""
from __future__ import annotations

import shutil
from pathlib import Path

from framecraft.media import atomic_write_json, decode, sha256_file, write_image

from .base import Meta, PublishResult, facts
from .platforms import PLATFORMS, pick


def publish_all(video, meta: Meta, out, platforms: str | list[str] = "all", *, dry_run: bool | None = None, approve_publish: bool = False,
                publishers: dict | None = None) -> list[PublishResult]:
    """OUT/video.mp4 and cover.jpg are shared; OUT/<platform>/ holds post.json, post.md, precheck.json and, after a send, receipt.json.

    One platform that fails does not stop the others. publishers replaces classes, for tests or your own adapters."""
    video, out, names = Path(video), Path(out), pick(platforms)
    f = facts(video)
    out.mkdir(parents=True, exist_ok=True)
    film = out / "video.mp4"
    if film.resolve() != video.resolve():
        shutil.copyfile(video, film)
    f["bytes"], f["sha256"] = film.stat().st_size, sha256_file(film)  # what is sent, whatever happens to the source meanwhile
    index = min(round(meta.cover_s * f["fps"]), f["frames"] - 1)
    write_image(out / "cover.jpg", next(iter(decode(film, f["width"], f["height"], start=index, count=1))))
    results = [(publishers or PLATFORMS)[n]().publish(film, meta, out / n, f=f, dry_run=dry_run, approve_publish=approve_publish) for n in names]
    atomic_write_json(out / "manifest.json", {"video": {"file": "video.mp4", "sha256": f["sha256"]},
                                              "cover": {"file": "cover.jpg", "sha256": sha256_file(out / "cover.jpg"), "frame": index},
                                              "results": [r.model_dump() for r in results]})
    return results
