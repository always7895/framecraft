"""Hand a film to Postiz (https://postiz.com), self-hosted or cloud, which posts it to the channels connected there. Plain HTTP against its public API:
https://docs.postiz.com/public-api

Only POSTIZ_API_URL and POSTIZ_API_KEY are read. The address ends in /public/v1: https://api.postiz.com/public/v1, or https://YOUR-HOST/api/public/v1.
Channels and the time are in meta.json:

  "postiz": {"channels": [{"id": "ID-OF-THE-CHANNEL", "type": "youtube"}], "schedule_at": "2027-01-15T18:00:00+08:00"}

"mode": "draft" makes a draft in Postiz; "direct" schedules the post, or posts now without schedule_at. It is never part of --platforms all: it reaches the
same accounts as the direct platforms, and the film would be posted twice.
"""
from __future__ import annotations

import os
import urllib.parse
from datetime import UTC, datetime, timedelta

from .base import Meta, PublishError, Row, SocialPublisher

KNOWN = {"youtube": "youtube_shorts", "tiktok": "tiktok", "instagram": "instagram_reels", "instagram-standalone": "instagram_reels", "x": "x_video"}  # type: our limits
MAY_BE_PRIVATE = {"youtube", "tiktok"}
OWNED = {"__type", "type", "title", "privacy_level", "content_posting_method", "tags", "made_with_ai", "video_made_with_ai", "selfDeclaredMadeForKids",
         "paid_partnership", "brand_content_toggle", "brand_organic_toggle"}  # for known types these come from the other fields of meta.json


def iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.000Z")


class Postiz(SocialPublisher):
    name, title = "postiz", "Postiz"
    env = ("POSTIZ_API_KEY", "POSTIZ_API_URL")
    in_all = False
    refresh = "not needed for an API key"
    max_s, max_bytes = 600, 1024**3
    note = ("Optional bridge to more than 20 networks. The limits of YouTube, TikTok, Instagram and X are checked here; those of other networks are not. "
            "A film sent directly to an account is not recognised when Postiz sends it to the same account.")

    # ---------- offline ----------
    def precheck(self, f, meta):
        from .platforms import PLATFORMS
        rows = super().precheck(f, meta)
        for c in meta.postiz.channels if meta.postiz else ():
            if c.type not in KNOWN:
                rows.append(Row(check=f"{c.type} limits", value="not checked", limit="see the documents of that network", ok=False, level="warning"))
                continue
            theirs = PLATFORMS[KNOWN[c.type]]()
            shared = {"container", "video codec", "audio", "aspect ratio", "resolution", "cover time"}
            rows += [r.model_copy(update={"check": f"{c.type} {r.check}"}) for r in theirs.precheck(f, meta) if r.check not in shared]
        return rows

    def text_rows(self, meta):
        o = meta.postiz
        rows = [Row(check="channels", value=len(o.channels) if o else 0, limit='at least 1 in "postiz" of meta.json', ok=bool(o))]
        if not o:
            return rows
        if meta.mode == "direct":
            open_only = sorted({c.type for c in o.channels} - MAY_BE_PRIVATE)
            rows.append(Row(check="privacy", value=meta.privacy, limit=f'"public" to confirm: posts on {", ".join(open_only) or "these channels"} are visible to others',
                            ok=not open_only or meta.privacy == "public"))
            if o.schedule_at:
                rows.append(Row(check="schedule_at", value=iso(o.schedule_at), limit="in the future", ok=o.schedule_at > datetime.now(UTC)))
        for c in o.channels:
            if c.type in KNOWN and (bad := sorted(OWNED & c.settings.keys())):
                rows.append(Row(check=f"{c.type} settings", value=", ".join(bad), limit="set these with the other fields of meta.json", ok=False))
            if c.type == "youtube":
                rows.append(Row(check="youtube title", value=len(meta.title), limit="2 characters or more", ok=len(meta.title) >= 2))
        return rows

    @staticmethod
    def _content(kind: str, meta: Meta) -> str:
        from .platforms import XVideo
        return meta.caption(title=False, chapters=True) or meta.title if kind == "youtube" else XVideo().text(meta) if kind == "x" else meta.caption()

    @staticmethod
    def _settings(kind: str, meta: Meta, extra: dict) -> dict:
        from .platforms import TikTok
        base = {
            "youtube": {"title": meta.title, "type": meta.privacy, "selfDeclaredMadeForKids": "yes" if meta.made_for_kids else "no",
                        "tags": [{"value": t, "label": t} for t in meta.tags], "made_with_ai": meta.made_with_ai},
            "tiktok": {"title": meta.title[:90], "privacy_level": TikTok.PRIVACY[meta.privacy], "duet": False, "stitch": False, "comment": True, "autoAddMusic": "no",
                       "brand_content_toggle": meta.paid_partnership, "brand_organic_toggle": meta.own_brand, "video_made_with_ai": meta.made_with_ai,
                       "content_posting_method": "DIRECT_POST"},
            "instagram": {"post_type": "post", "made_with_ai": meta.made_with_ai, "paid_partnership": meta.paid_partnership},
            "x": {"who_can_reply_post": "everyone", "made_with_ai": meta.made_with_ai, "paid_partnership": meta.paid_partnership},
        }.get(kind.removesuffix("-standalone") if kind in KNOWN else kind, {})
        return {**base, **extra, "__type": kind}

    def request(self, meta, f):
        o = meta.postiz
        at = o.schedule_at if o and o.schedule_at else datetime.now(UTC)
        return {"type": "draft" if meta.mode == "draft" else "schedule" if o and o.schedule_at else "now", "date": iso(at), "shortLink": False, "tags": [],
                "posts": [{"integration": {"id": c.id}, "value": [{"content": self._content(c.type, meta), "image": []}], "settings": self._settings(c.type, meta, c.settings)}
                          for c in (o.channels if o else ())]}

    # ---------- network ----------
    def _base(self) -> str:
        url = os.environ["POSTIZ_API_URL"].strip().rstrip("/")
        parts = urllib.parse.urlsplit(url)
        if not parts.hostname or parts.username or parts.query or parts.fragment or not parts.path.endswith("/public/v1"):
            raise PublishError("POSTIZ_API_URL has to look like https://api.postiz.com/public/v1 or https://YOUR-HOST/api/public/v1")
        self.hosts = (parts.hostname,)
        return url

    def _api(self, method: str, path: str, body=None, headers: dict | None = None, *, final: bool = False):
        # Postiz takes the key as it is, without "Bearer"
        return self._call(method, self._base() + path, {"Authorization": self.token(), **(headers or {})}, body, final=final, auth="")[2]

    def send(self, video, meta, f):
        there = {x["id"]: x for x in self._api("GET", "/integrations")}
        for c in meta.postiz.channels:
            x = there.get(c.id)
            if not x or x.get("disabled"):
                raise PublishError(f"channel {c.id} is {'disabled' if x else 'not connected'} in Postiz")
            if x["identifier"] != c.type:
                raise PublishError(f"channel {c.id} is {x['identifier']}, not {c.type}")
        edge = "framecraft-" + f["sha256"][:32]
        # shortcut: the film is read into memory, fine up to the limit of 1 GB; stream it if larger films are ever allowed
        form = (f'--{edge}\r\nContent-Disposition: form-data; name="file"; filename="video.mp4"\r\nContent-Type: video/mp4\r\n\r\n').encode() + \
            video.read_bytes() + f"\r\n--{edge}--\r\n".encode()
        media = self._api("POST", "/upload", form, {"Content-Type": f"multipart/form-data; boundary={edge}"})
        body = self.request(meta, f)
        for p in body["posts"]:
            p["value"][0]["image"] = [{"id": media["id"], "path": media["path"], "thumbnailTimestamp": round(meta.cover_s * 1000)}]
        ids = [x["postId"] for x in self._api("POST", "/posts", body, final=True)]
        self._note(remote_id=f"{','.join(ids)}@{body['date']}")
        if len(ids) != len(body["posts"]):
            raise TypeError(f"Postiz made {len(ids)} posts for {len(body['posts'])} channels")  # unknown: some may exist
        if body["type"] == "draft":
            return "drafted", ",".join(ids), "finish the draft in Postiz"
        when = f"at {body['date']}" if body["type"] == "schedule" else "now"
        return "processing", ",".join(ids), f"Postiz took the film and posts it {when}; run the same command again to ask, it will not be sent twice"

    def check(self, remote_id):
        ids, _, date = remote_id.partition("@")
        wanted, at = ids.split(","), datetime.fromisoformat(date)
        span = urllib.parse.urlencode({"startDate": iso(at - timedelta(days=1)), "endDate": iso(at + timedelta(days=1))})
        found = {p["id"]: p for p in self._api("GET", f"/posts?{span}")["posts"] if p["id"] in wanted}
        states = [found[i]["state"] if i in found else "missing" for i in wanted]
        if (one := set(states)) == {"PUBLISHED"}:
            return "published", ids, " ".join(u for i in wanted if (u := found[i].get("releaseURL")))
        if one == {"DRAFT"}:
            return "drafted", ids, "finish the draft in Postiz"
        if one == {"ERROR"}:
            return "failed", ids, "; ".join(str(found[i].get("error") or "no reason given") for i in wanted)
        if "missing" not in one and "QUEUE" in one:
            return "processing", ids, f"Postiz says {', '.join(states)}"
        # some channels have it and some do not: sending again would post twice, so a person decides
        return "unknown", ids, f"Postiz says {', '.join(states)}"
