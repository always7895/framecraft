"""Stock footage from Pexels and Pixabay for shots with a stock_query. Reads PEXELS_API_KEY and PIXABAY_API_KEY.

Search answers and clips are kept in the folder stock of FRAMECRAFT_STATE_DIR (~/.framecraft), so the same query gives the same clip again without
the network, and without a key. Delete that folder to search afresh. Provider, page, creator and licence go into provenance.json.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Collection
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from framecraft import __version__
from framecraft.backends.base import BackendError, SourceRef, Strict
from framecraft.media import atomic_write_json, probe, sha256_file, sha256_json
from framecraft.net_guard import NoRedirect as _NoRedirect
from framecraft.net_guard import SafeHTTPHandler, SafeHTTPSHandler
from framecraft.publish.receipts import state_dir

KEYS = {"pexels": "PEXELS_API_KEY", "pixabay": "PIXABAY_API_KEY"}  # in the order they are asked
HOSTS = {"pexels": ("api.pexels.com", "videos.pexels.com"), "pixabay": ("pixabay.com", "cdn.pixabay.com")}
RIGHTS = {"pexels": {"license_id": "Pexels License", "license_url": "https://www.pexels.com/license/", "commercial_use": "allowed"},
          "pixabay": {"license_id": "Pixabay Content License", "license_url": "https://pixabay.com/service/license-summary/", "commercial_use": "allowed"}}
CAVEAT = ("The licence covers the footage only. Recognizable people, brands, artworks and private property are not cleared; "
          "do not suggest that they endorse anything, and do not pass the clip on unchanged.")
TRIES, MAX_WAIT_S, MAX_BYTES = 4, 60, 512 * 1024**2
_open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open


class StockError(BackendError):
    """No clip could be found or fetched."""


class File(Strict):
    url: str
    width: int
    height: int


class Found(Strict):
    provider: str
    page: str
    creator: str
    seconds: float
    files: tuple[File, ...]


class Clip(Strict):
    source: SourceRef
    provider: str
    rights: dict[str, str]
    caveat: str = CAVEAT


def available() -> list[str]:
    return [name for name, env in KEYS.items() if os.environ.get(env)]


def _allowed(provider: str, url: str) -> bool:
    u = urllib.parse.urlsplit(url)
    return u.scheme == "https" and u.hostname in HOSTS[provider]


def _get(provider: str, url: str, headers: dict[str, str], use: Callable, sleep: Callable[[float], None]):
    """use(response), with polite retries. Messages never hold the address, because the Pixabay key is part of it."""
    if not _allowed(provider, url):
        raise StockError(f"{provider}: refused to contact another host")
    why = ""
    for i in range(TRIES):
        wait = 2.0 ** i
        try:
            with _open(urllib.request.Request(url, headers={"User-Agent": f"framecraft-studio/{__version__}", **headers}), timeout=60) as r:
                return use(r)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise StockError(f"{provider}: HTTP {e.code}, check {KEYS[provider]}") from None
            if e.code != 429 and e.code < 500:
                raise StockError(f"{provider}: HTTP {e.code}") from None
            why, asked = f"HTTP {e.code}", e.headers.get("Retry-After", "") if e.headers else ""
            if asked.isdigit():
                wait = max(wait, int(asked))
        except (OSError, http.client.HTTPException) as e:
            why = f"connection failed ({type(e).__name__})"
        if wait > MAX_WAIT_S:
            raise StockError(f"{provider}: {why}, asks to wait {wait:.0f} s; try again later")
        if i < TRIES - 1:
            sleep(wait)
    raise StockError(f"{provider}: {why} after {TRIES} tries; try again later")


def _ask(provider: str, query: str, shape: str, sleep) -> list[Found]:
    key = os.environ[KEYS[provider]]
    if provider == "pexels":
        url, headers = "https://api.pexels.com/v1/videos/search?" + urllib.parse.urlencode({"query": query, "orientation": shape, "per_page": 80}), {"Authorization": key}
    else:  # Pixabay has no filter for the orientation, so we ask for many and choose ourselves
        url, headers = "https://pixabay.com/api/videos/?" + urllib.parse.urlencode({"key": key, "q": query, "video_type": "film", "safesearch": "true", "per_page": 200}), {}
    try:
        got = _get(provider, url, headers, lambda r: json.loads(r.read()), sleep)
        if provider == "pexels":
            return [Found(provider=provider, page=v["url"], creator=v["user"]["name"], seconds=v["duration"],
                          files=tuple(File(url=f["link"], width=f["width"], height=f["height"]) for f in v["video_files"]
                                      if f.get("file_type") == "video/mp4" and f.get("width") and f.get("height"))) for v in got["videos"]]
        return [Found(provider=provider, page=v["pageURL"], creator=v["user"], seconds=v["duration"],
                      files=tuple(File(url=f["url"], width=f["width"], height=f["height"]) for f in v["videos"].values()
                                  if f.get("url") and f.get("width") and f.get("height"))) for v in got["hits"]]
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise StockError(f"{provider}: unusable answer ({type(e).__name__})") from None


def search(provider: str, query: str, shape: str, folder: Path, sleep: Callable[[float], None] = time.sleep) -> list[Found]:
    """Results in the order of the provider. Kept until the cache folder is deleted; Pixabay asks for at least 24 hours."""
    f, kind = folder / f"search-{sha256_json([1, provider, query.casefold(), shape])[:32]}.json", TypeAdapter(list[Found])
    if f.is_file():
        try:
            return kind.validate_json(f.read_bytes())
        except ValidationError:
            pass  # damaged: ask again
    if not os.environ.get(KEYS[provider]):
        return []
    found = _ask(provider, query, shape, sleep)
    if found:
        folder.mkdir(parents=True, exist_ok=True)
        atomic_write_json(f, [x.model_dump(mode="json") for x in found])
    return found


def _pick(x: Found, width: int, height: int) -> File | None:
    """The smallest file that fills the film, else the largest one of at least half its size."""
    side = (width > height) - (width < height)
    files = [f for f in x.files if _allowed(x.provider, f.url) and (not side or (f.width > f.height) - (f.width < f.height) == side)]
    full = [f for f in files if f.width >= width and f.height >= height]
    best = min(full, key=lambda f: f.width * f.height) if full else max(files, key=lambda f: f.width * f.height, default=None)
    return best if best and best.width * 2 >= width and best.height * 2 >= height else None


def _download(x: Found, file: File, folder: Path, sleep) -> Path:
    out = folder / f"{sha256_json(file.url)[:32]}.mp4"
    mark = out.with_suffix(".json")
    try:
        if json.loads(mark.read_text(encoding="utf-8"))["sha256"] == sha256_file(out):
            return out
    except (OSError, ValueError, KeyError, TypeError):
        pass  # not there, or damaged
    part = out.with_suffix(f".{os.getpid()}.part")

    def save(r) -> None:
        size, want = 0, r.headers.get("Content-Length")
        with open(part, "wb") as f:
            while data := r.read(1 << 20):
                size += len(data)
                if size > MAX_BYTES:
                    raise StockError(f"{x.provider}: the clip is larger than {MAX_BYTES >> 20} MB")
                f.write(data)
        if want and size != int(want):
            raise http.client.IncompleteRead(b"", int(want) - size)

    try:
        _get(x.provider, file.url, {}, save, sleep)
        try:
            probe(part)
        except (RuntimeError, ValueError):
            raise StockError(f"{x.provider}: the clip cannot be decoded") from None
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    atomic_write_json(mark, {"sha256": sha256_file(out), "page": x.page})
    return out


def fetch(query: str, seconds: float, width: int = 1080, height: int = 1920, *, used: Collection[str] = (), folder: Path | None = None,
          sleep: Callable[[float], None] = time.sleep) -> Clip:
    """The first clip that is long enough and has the shape of the film. used: pages of clips that are already in it."""
    folder, shape = folder or state_dir() / "stock", "portrait" if height > width else "landscape" if width > height else "square"
    tried = []
    for provider in KEYS:
        try:
            found = search(provider, query, shape, folder, sleep)
            for x in found:
                # the providers give whole seconds, so one is kept in reserve
                if x.page not in used and x.seconds >= seconds + 1 and (file := _pick(x, width, height)):
                    path = _download(x, file, folder, sleep)
                    return Clip(source=SourceRef(path=path), provider=provider, rights={**RIGHTS[provider], "source_url": x.page, "creator": x.creator,
                                                                                       "attribution": f"Video by {x.creator} on {provider.capitalize()}"})
            if found or os.environ.get(KEYS[provider]):
                tried.append(f"{provider}: no unused {shape} clip of {seconds + 1:g} s or more")
        except StockError as e:
            tried.append(str(e))
    raise StockError(f'stock_query "{query}": ' + ("; ".join(tried) or f"set {' or '.join(KEYS.values())}"))
