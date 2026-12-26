"""Common publishing interface: checks, a dry run by default, and one guarded path to the network.

Nothing is sent unless approve_publish=True is passed AND the token is in the environment AND every hard check passes. Tokens are read
at send time from environment variables only; they never reach a file, a log or an error message. There is no browser automation here:
a platform without a usable public API gets a hand-upload package instead.
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import AwareDatetime, Field, model_validator

from reelforge.backends.base import Quiet, Strict
from reelforge.media import atomic_write_json, is_draft, probe, sha256_file
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler
from reelforge.schema.provenance import Provenance

from .receipts import Receipt, Receipts


class PublishError(RuntimeError):
    """The platform refused the request, or the answer was unusable."""


class OutcomeUnknown(PublishError):
    """The connection broke after the request left. The platform may or may not have acted on it."""


class LocalText(Strict):
    title: str | None = None
    description: str | None = None
    tags: tuple[str, ...] | None = None


class Chapter(Strict):
    at_s: float = Field(ge=0)
    text: str = Field(min_length=1)


class PostizChannel(Strict):
    id: str = Field(pattern=r"^[\w-]{1,64}$")          # of the channel in Postiz
    type: str = Field(pattern=r"^[a-z0-9-]{1,40}$")   # its network as Postiz calls it: youtube, tiktok, instagram, x, linkedin, threads ...
    settings: dict[str, Any] = {}                     # more settings of that network, see the documents of Postiz


class PostizTarget(Strict):
    """Where the platform postiz sends the film."""
    channels: tuple[PostizChannel, ...] = Field(min_length=1)
    schedule_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _once(self):
        if len({c.id for c in self.channels}) != len(self.channels):
            raise ValueError("a channel is listed twice")
        return self


class Meta(Quiet):
    """What goes next to the film. Safe defaults: private, draft."""
    title: str = Field(min_length=1)
    description: str = ""
    tags: tuple[str, ...] = ()
    language: str = Field(default="en", pattern=r"^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$")
    localizations: dict[str, LocalText] = {}  # language: text. YouTube sends all; every package lists all
    overrides: dict[str, LocalText] = {}      # platform: text used there instead
    chapters: tuple[Chapter, ...] = ()
    cover_s: float = Field(default=0, ge=0)
    privacy: Literal["private", "unlisted", "public"] = "private"
    mode: Literal["draft", "direct"] = "draft"  # TikTok: inbox draft or direct post
    made_with_ai: bool = True         # sent as the platform's AI disclosure; set it to match your film
    made_for_kids: bool = False
    paid_partnership: bool = False
    own_brand: bool = False
    postiz: PostizTarget | None = None  # only for the platform postiz
    cover_mode: Literal["fixed", "smart"] = "fixed"
    NEW: ClassVar[frozenset[str]] = frozenset({"postiz", "cover_mode"})

    @model_validator(mode="after")
    def _known(self):
        from .platforms import all_platforms
        if bad := self.overrides.keys() - all_platforms().keys():
            raise ValueError(f"overrides for unknown platforms {sorted(bad)}")
        return self

    def on(self, platform: str) -> Meta:
        o = self.overrides.get(platform)
        return self.model_copy(update=o.model_dump(exclude_none=True)) if o else self

    def hashtags(self) -> list[str]:
        return ["#" + x for t in self.tags if (x := re.sub(r"[\W_]+", "", t))]

    def timestamps(self) -> str:
        return "\n".join(f"{int(c.at_s) // 60:02d}:{int(c.at_s) % 60:02d} {c.text}" for c in self.chapters)

    def caption(self, *, title: bool = True, chapters: bool = False) -> str:
        parts = [self.title if title else "", self.description, self.timestamps() if chapters else "", " ".join(self.hashtags())]
        return "\n\n".join(x for x in parts if x)


class Row(Strict):
    """One line of a check report. error blocks sending, warning does not."""
    check: str
    value: Any
    limit: str
    ok: bool
    level: Literal["error", "warning"] = "error"


class PublishResult(Strict):
    platform: str
    status: Literal["dry_run", "package_only", "blocked", "processing", "drafted", "published", "failed", "unknown", "already_sent"]
    detail: str = ""
    post_id: str = ""
    remote_id: str = ""  # the platform's id of the upload; the same command asks about it again
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def facts(video) -> dict:
    """probe() plus the facts platforms ask for."""
    video = Path(video)
    info = probe(video)
    num, den = map(int, info["fps"].split("/"))
    return {**info, "fps": num / den, "duration_s": round(info["frames"] * den / num, 3), "bytes": video.stat().st_size, "container": video.suffix.lower().lstrip("."),
            "sha256": sha256_file(video), "draft": is_draft(video)}


def https(method: str, url: str, headers: dict[str, str], body: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
    """The only function here that touches the network. https only, no redirects. Plain http is for a server on this machine, such as a Postiz of your own."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")):
        raise PublishError("only https addresses are allowed")
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open(request, timeout=300) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        text = e.read().decode("utf-8", "replace")[:300]
        raise (OutcomeUnknown if e.code >= 500 else PublishError)(f"HTTP {e.code}: {text}") from None
    except (OSError, http.client.HTTPException) as e:
        raise OutcomeUnknown(f"connection failed: {e}") from None


_ASPECT_RATIOS: dict[str, float] = {"9:16": 9 / 16, "16:9": 16 / 9, "1:1": 1.0}


class SocialPublisher(ABC):
    """One platform. Subclasses set the limits and implement text_rows(), request() and send()."""
    name: str
    title: str
    env: tuple[str, ...] = ()       # variables needed to send; the first is the token
    aspects: tuple[str, ...] = ("9:16",)
    max_s: float = 60
    min_s: float = 1
    max_bytes: int = 512 * 1024**2
    fps: tuple[float, float] = (23, 60)
    public_only = False             # the API has no private or draft option
    in_all = True                   # part of "all"; False for a bridge that reaches the same accounts again
    hosts: tuple[str, ...] = ()     # the token and the film go to these hosts only
    account_env = ""                # variable that names the account in receipts
    refresh = "not supported: replace the token by hand when it expires"
    note = ""

    def __init__(self, http: Callable = https, sleep: Callable[[float], None] = time.sleep):
        self._http, self._sleep = http, sleep
        self._final = False         # the request that makes the post exist has been sent
        self._note: Callable[..., None] = lambda **changes: None  # writes to the receipt while a film is being sent
        self._secrets: list[str] = []  # values that came from a platform and must not be shown

    # ---------- offline ----------
    @property
    def direct(self) -> bool:
        return bool(self.env)

    def missing_env(self) -> list[str]:
        return [e for e in self.env if not os.environ.get(e)]

    @property
    def account_id(self) -> str:
        """Without the variable every film counts as sent to the same account, which can only stop a post, never repeat one."""
        return os.environ.get(self.account_env) or "default"

    def token(self) -> str:
        return os.environ[self.env[0]]

    def precheck(self, f: dict, meta: Meta) -> list[Row]:
        """Film and text against this platform. f comes from facts()."""
        ratio = f["width"] / f["height"]
        aspect_ok = any(abs(ratio - _ASPECT_RATIOS[a]) < 0.01 for a in self.aspects if a in _ASPECT_RATIOS)
        aspect_limit = ", ".join(self.aspects)
        return [
            Row(check="container", value=f["container"], limit="mp4", ok=f["container"] == "mp4"),
            Row(check="video codec", value=f"{f['codec']} {f['pix_fmt']}", limit="h264 yuv420p", ok=(f["codec"], f["pix_fmt"]) == ("h264", "yuv420p")),
            Row(check="audio", value=f"{f['audio_codec'] or 'none'} {f['sample_rate']} Hz, {f['channels']} ch", limit="aac, up to 48 kHz, mono or stereo",
                ok=f["audio_codec"] == "aac" and f["sample_rate"] <= 48000 and f["channels"] <= 2),
            Row(check="aspect ratio", value=f"{f['width']}x{f['height']}", limit=aspect_limit, ok=aspect_ok),
            Row(check="resolution", value=f"{f['width']}x{f['height']}", limit="at least 540x960", ok=min(f["width"], f["height"]) >= 540),
            Row(check="duration", value=f"{f['duration_s']:g} s", limit=f"{self.min_s:g} to {self.max_s:g} s", ok=self.min_s <= f["duration_s"] <= self.max_s),
            Row(check="frame rate", value=round(f["fps"], 3), limit=f"{self.fps[0]:g} to {self.fps[1]:g}, constant", ok=self.fps[0] <= f["fps"] <= self.fps[1] and f["cfr"]),
            Row(check="file size", value=f"{f['bytes'] / 1024**2:.1f} MB", limit=f"{self.max_bytes / 1024**2:g} MB", ok=f["bytes"] <= self.max_bytes),
            Row(check="cover time", value=f"{meta.cover_s:g} s", limit="inside the film", ok=meta.cover_s < f["duration_s"]),
            *self.text_rows(meta)]

    @abstractmethod
    def text_rows(self, meta: Meta) -> list[Row]:
        """Text limits."""

    @abstractmethod
    def request(self, meta: Meta, f: dict) -> dict:
        """The text and settings this platform receives. Shown in a dry run and used by send(), so both are the same."""

    # ---------- network ----------
    def _call(self, method: str, url: str, headers: dict | None = None, body=None, *, final: bool = False, auth: str = "Bearer") -> tuple[int, dict, Any]:
        """JSON in, JSON out. final=True marks the request that creates the post; after it a broken connection is not safe to retry."""
        host = urllib.parse.urlsplit(url).hostname or ""
        if not any(host == h or h.startswith(".") and host.endswith(h) for h in self.hosts):
            raise PublishError(f"refused to contact {host or 'an empty address'}")
        headers = {"Authorization": f"{auth} {self.token()}", **(headers or {})} if auth else dict(headers or {})
        if isinstance(body, dict):
            body, headers["Content-Type"] = json.dumps(body, ensure_ascii=False).encode(), "application/json; charset=UTF-8"
        if final and not self._final:
            self._final = True
            self._note(final_sent=True)
        status, got, raw = self._http(method, url, headers, body)
        try:
            return status, got, json.loads(raw) if raw else {}
        except ValueError:
            return status, got, {}

    def send(self, video: Path, meta: Meta, f: dict) -> tuple[str, str, str]:
        """Upload and post. Returns (status, post id, detail). Calls self._note(remote_id=...) as soon as the platform names the upload."""
        raise PublishError(f"{self.title} has no direct upload here")

    def check(self, remote_id: str) -> tuple[str, str, str]:
        """Ask what became of an upload: (status, post id, detail). "unknown" when the platform does not tell."""
        return "unknown", "", "this platform does not report on an upload"

    def _clean(self, text: str) -> str:
        for v in (*self._secrets, *(os.environ.get(e) for e in self.env)):
            if v:
                text = text.replace(v, "***")
        return text

    def publish(self, video, meta: Meta, folder, *, f: dict | None = None, dry_run: bool | None = None, approve_publish: bool = False,
                provenance: Provenance | None = None, rights_confirmed: bool = False, brief_id: str = "", variant: str = "",
                force_republish: bool = False, receipts: Receipts | None = None) -> PublishResult:
        """Write the package for this platform into `folder` and, only when approved, send it.

        dry_run defaults to True unless approve_publish is given; an explicit dry_run=True always wins.

        Rights: with a provenance record, a commercial film is blocked while any asset is forbidden or unknown. Without one, sending needs
        rights_confirmed, the word of a person. Receipts are kept per user, so the same film, or another encode of the same brief and
        variant, is not posted twice; force_republish goes past them. A second call also asks the platform about an unfinished upload."""
        video, folder, meta = Path(video), Path(folder), meta.on(self.name)
        f = f or facts(video)
        folder.mkdir(parents=True, exist_ok=True)
        rows, sending = self.precheck(f, meta), approve_publish and not dry_run
        problems = provenance.problems(f["sha256"]) if provenance else [] if rights_confirmed else ["no provenance.json"]
        rows.append(Row(check="rights", value="; ".join(problems) or "declared" if provenance else problems[0] if problems else "confirmed by you",
                        limit="every asset cleared for the intended use", ok=not problems, level="error" if provenance or sending and self.direct else "warning"))
        if f.get("draft"):
            rows.append(Row(check="draft", value="made with --draft", limit="a film that passed the gates", ok=False))
        errors = tuple(f"{r.check}: {r.value}, limit {r.limit}" for r in rows if not r.ok and r.level == "error")
        warnings = tuple(f"{r.check}: {r.value}, limit {r.limit}" for r in rows if not r.ok and r.level == "warning")
        atomic_write_json(folder / "precheck.json", {"platform": self.name, "verdict": "FAIL" if errors else "PASS", "note": self.note, "film": f,
                                                     "checks": [r.model_dump() for r in rows]})
        atomic_write_json(folder / "post.json", {"platform": self.name, "request": self.request(meta, f), "title": meta.title, "description": meta.description,
                                                 "hashtags": meta.hashtags(), "timestamps": meta.timestamps(), "language": meta.language,
                                                 "localizations": {k: v.model_dump(exclude_none=True) for k, v in meta.localizations.items()}})
        (folder / "post.md").write_text(self.sheet(meta, rows), encoding="utf-8", newline="\n")

        def result(status, detail="", post_id="", remote_id=""):
            return PublishResult(platform=self.name, status=status, detail=detail, post_id=post_id, remote_id=remote_id, errors=errors, warnings=warnings)

        if errors:
            return result("blocked", "fix the errors first")
        if not sending:
            return result("dry_run", "nothing was sent")
        if not self.direct:
            return result("package_only", self.note)
        if missing := self.missing_env():
            return result("package_only", f"not sent: set {', '.join(missing)}")
        if self.public_only and meta.privacy != "public":
            return result("blocked", f'{self.title} can only post publicly; set "privacy": "public" to confirm that')
        return self._send_once(video, meta, f, result, receipts or Receipts(), force_republish,
                               Receipt(platform=self.name, account_id=self.account_id, sha256=f["sha256"], brief_id=brief_id, variant=variant))

    def _send_once(self, video: Path, meta: Meta, f: dict, result: Callable, book: Receipts, force: bool, new: Receipt) -> PublishResult:
        busy = "another process is sending this film right now"
        with book.sending(new.key) as mine:
            if not mine:
                return result("already_sent", busy)
            while old := book.claim(new, force=force):
                with book.sending(old.key) if old.key != new.key else contextlib.nullcontext(True) as idle:
                    if not idle:
                        return result("already_sent", busy)
                    if old.status != "sending" or old.final_sent:
                        return self._follow_up(old, book, result)
                    # an earlier run died before the request that creates the post
                    book.update(old.key, status="failed", detail="interrupted before anything was posted")
            self._final, self._note = False, lambda **changes: book.update(new.key, **changes)

            def record(status, post_id="", detail=""):
                self._note(status=status, post_id=post_id, detail=detail)
                return result(status, detail, post_id, book.read()[new.key].remote_id)

            try:
                return record(*self.send(video, meta, f))
            except OutcomeUnknown as e:
                return record("unknown" if self._final else "failed", detail=self._clean(str(e)))
            except (PublishError, KeyError, TypeError, OSError) as e:
                # an unusable answer after the last request does not prove that nothing was posted
                refused = isinstance(e, PublishError)
                return record("failed" if refused or not self._final else "unknown", detail=self._clean(f"{type(e).__name__}: {e}"))
            finally:
                self._note = lambda **changes: None

    def _follow_up(self, old: Receipt, book: Receipts, result: Callable) -> PublishResult:
        """This film has a receipt. Nothing is sent; an open one is brought up to date first."""
        again = "use --force-republish to post it again on purpose"
        if old.status in ("drafted", "published"):
            return result("already_sent", f"the receipt says {old.status}; {again}", old.post_id, old.remote_id)
        status, post_id, detail = "unknown", old.post_id, ""
        if old.remote_id:
            try:
                status, post_id, detail = self.check(old.remote_id)
            except (PublishError, KeyError, TypeError, OSError) as e:
                detail = self._clean(f"{type(e).__name__}: {e}")
        if status == "unknown":
            return result("unknown", f"not sent again: the receipt says {old.status}; look at the account, then {again}. {detail}".strip(), post_id, old.remote_id)
        book.update(old.key, status=status, post_id=post_id, detail=detail)
        return result(status, detail or f"the earlier upload is now {status}", post_id, old.remote_id)

    def sheet(self, meta: Meta, rows: Sequence[Row]) -> str:
        """post.md: text to paste by hand, in every language, plus the checks."""
        out = [f"# {self.title}", "", self.note, "", f"## {meta.language}", "", "```text", meta.title, "```", "", "```text", meta.caption(title=False, chapters=True), "```"]
        for lang, x in meta.localizations.items():
            m = meta.model_copy(update=x.model_dump(exclude_none=True))
            out += ["", f"## {lang}", "", "```text", m.title, "```", "", "```text", m.caption(title=False), "```"]
        out += ["", "## Checks", "", "| Check | Value | Limit | Result |", "|---|---|---|---|"]
        out += [f"| {r.check} | {r.value} | {r.limit} | {'PASS' if r.ok else r.level.upper()} |" for r in rows]
        return "\n".join(out) + "\n"
