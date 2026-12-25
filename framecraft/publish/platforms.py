"""The six platforms. Limits were read from the official API documents in December 2026 unless a note says otherwise. Check them again
before you rely on them: platforms change limits without notice.

Direct API: youtube_shorts, tiktok, instagram_reels, x_video. Package only: bilibili, xiaohongshu_douyin. On request: postiz, a bridge in postiz.py.
Other packages add platforms through the entry point group framecraft.publishers, see framecraft/plugins.py.
"""
from __future__ import annotations

import os
import re
import urllib.parse

from framecraft import plugins

from .base import Meta, PublishError, Row, SocialPublisher
from .postiz import Postiz

MB = 1024**2


def _length(check: str, text: str, limit: int, level="error", *, empty_ok: bool = True) -> Row:
    return Row(check=check, value=len(text), limit=f"{limit} characters", ok=len(text) <= limit and (empty_ok or bool(text)), level=level)


class YouTubeShorts(SocialPublisher):
    """YouTube Data API v3, videos.insert with a resumable session. There is no Shorts flag: YouTube decides from shape and length."""
    name, title = "youtube_shorts", "YouTube Shorts"
    env = ("FRAMECRAFT_YOUTUBE_TOKEN",)  # scope youtube.upload; valid for about an hour
    refresh_env = ("YOUTUBE_REFRESH_TOKEN", "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET")  # used instead when all three are set
    account_env = "FRAMECRAFT_YOUTUBE_ACCOUNT"
    refresh = "supported with YOUTUBE_REFRESH_TOKEN, YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET"
    max_s, fps = 60, (23, 60)
    hosts = ("www.googleapis.com", "oauth2.googleapis.com")
    note = "YouTube accepts Shorts up to 180 s; this profile stays at 60 s. Google may lock uploads from unverified API projects to private."
    URL = "https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status"
    TOKEN_URL = "https://oauth2.googleapis.com/token"

    def _refreshable(self) -> bool:
        return all(os.environ.get(e) for e in self.refresh_env)

    def missing_env(self):
        return [] if self._refreshable() else super().missing_env()

    def token(self):
        if not self._refreshable():
            return super().token()
        if not self._secrets:
            token, client, secret = (os.environ[e] for e in self.refresh_env)
            self._secrets = [token, secret]
            form = urllib.parse.urlencode({"grant_type": "refresh_token", "refresh_token": token, "client_id": client, "client_secret": secret}).encode()
            got = self._call("POST", self.TOKEN_URL, {"Content-Type": "application/x-www-form-urlencoded"}, form, auth="")[2]
            if not got.get("access_token"):
                self._secrets = []
                raise PublishError("Google returned no access token")
            self._secrets.append(got["access_token"])
        return self._secrets[-1]

    def text_rows(self, meta):
        tags = sum(len(t) + 2 * (" " in t) for t in meta.tags) + max(0, len(meta.tags) - 1)
        body = meta.caption(title=False, chapters=True)
        return [_length("title", meta.title, 100), _length("description", body, 5000),
                Row(check="tags", value=tags, limit="500 characters in total", ok=tags <= 500),
                Row(check="characters", value="< or >" if re.search("[<>]", meta.title + body) else "ok", limit="no < or >", ok=not re.search("[<>]", meta.title + body))]

    def request(self, meta, f):
        body = {"snippet": {"title": meta.title, "description": meta.caption(title=False, chapters=True), "tags": list(meta.tags),
                            "defaultLanguage": meta.language, "categoryId": "22"},
                "status": {"privacyStatus": meta.privacy, "selfDeclaredMadeForKids": meta.made_for_kids, "containsSyntheticMedia": meta.made_with_ai}}
        if meta.localizations:
            body["localizations"] = {k: {"title": v.title or meta.title, "description": v.description or meta.description} for k, v in meta.localizations.items()}
        return body

    def send(self, video, meta, f):
        url = self.URL + (",localizations" if meta.localizations else "")
        _, head, _ = self._call("POST", url, {"X-Upload-Content-Type": "video/mp4", "X-Upload-Content-Length": str(f["bytes"])}, self.request(meta, f))
        # shortcut: one PUT without resume, fine for a 60 s film; send chunks if longer films are ever allowed
        _, _, got = self._call("PUT", head.get("location", ""), {"Content-Type": "video/mp4"}, video.read_bytes(), final=True)
        self._note(remote_id=got["id"])
        return "published", got["id"], ""


class TikTok(SocialPublisher):
    """Content Posting API v2. mode=draft goes to the creator's inbox (scope video.upload), mode=direct posts (scope video.publish)."""
    name, title = "tiktok", "TikTok"
    env = ("FRAMECRAFT_TIKTOK_TOKEN",)
    account_env = "FRAMECRAFT_TIKTOK_ACCOUNT"
    polls, poll_s = 60, 5  # five minutes; TikTok allows 30 status requests per minute
    max_s = 600
    max_bytes = 4096 * MB
    hosts = ("open.tiktokapis.com", ".tiktokapis.com")
    note = "TikTok limits apps that have not passed its audit to private posts. The longest film allowed depends on the account."
    API = "https://open.tiktokapis.com/v2/post/publish/"
    CHUNK = 10_000_000
    PRIVACY = {"private": "SELF_ONLY", "unlisted": "MUTUAL_FOLLOW_FRIENDS", "public": "PUBLIC_TO_EVERYONE"}

    def text_rows(self, meta):
        units = len(meta.caption().encode("utf-16-le")) // 2
        return [Row(check="caption", value=units, limit="2200 UTF-16 units", ok=units <= 2200)]

    def request(self, meta, f):
        size = f["bytes"]
        count = max(1, size // self.CHUNK)  # the last chunk takes the remainder
        body = {"source_info": {"source": "FILE_UPLOAD", "video_size": size, "chunk_size": self.CHUNK if count > 1 else size, "total_chunk_count": count}}
        if meta.mode == "direct":
            body["post_info"] = {"title": meta.caption(), "privacy_level": self.PRIVACY[meta.privacy], "video_cover_timestamp_ms": round(meta.cover_s * 1000),
                                 "brand_content_toggle": meta.paid_partnership, "brand_organic_toggle": meta.own_brand, "is_aigc": meta.made_with_ai}
        return body

    def _data(self, got: dict) -> dict:
        if got.get("error", {}).get("code") != "ok":
            raise PublishError(f"TikTok: {got.get('error')}")
        return got["data"]

    def send(self, video, meta, f):
        body = self.request(meta, f)
        if meta.mode == "direct":
            creator = self._data(self._call("POST", self.API + "creator_info/query/", body={})[2])
            if body["post_info"]["privacy_level"] not in creator["privacy_level_options"]:
                raise PublishError(f"this account allows {creator['privacy_level_options']}")
            if f["duration_s"] > creator["max_video_post_duration_sec"]:
                raise PublishError(f"this account allows {creator['max_video_post_duration_sec']} s")
        start = self._data(self._call("POST", self.API + ("video/init/" if meta.mode == "direct" else "inbox/video/init/"), body=body)[2])
        self._note(remote_id=start["publish_id"])
        info, size = body["source_info"], f["bytes"]
        with open(video, "rb") as fh:
            for i in range(info["total_chunk_count"]):
                last = i == info["total_chunk_count"] - 1
                data = fh.read() if last else fh.read(info["chunk_size"])
                at = i * info["chunk_size"]
                self._call("PUT", start["upload_url"], {"Content-Type": "video/mp4", "Content-Range": f"bytes {at}-{at + len(data) - 1}/{size}"}, data, final=last, auth="")
        # an upload is not a post yet: TikTok still processes the film and may refuse it
        for _ in range(self.polls):
            self._sleep(self.poll_s)
            try:
                status, post_id, detail = self.check(start["publish_id"])
            except (PublishError, KeyError, TypeError):
                continue  # a question that failed says nothing about the post
            if status != "processing":
                return status, post_id, detail
        return "processing", "", "TikTok is still processing the film; run the same command again to ask, it will not be sent twice"

    def check(self, remote_id):
        got = self._data(self._call("POST", self.API + "status/fetch/", body={"publish_id": remote_id})[2])
        state = got["status"]
        if state == "PUBLISH_COMPLETE":
            ids = got.get("publicaly_available_post_id") or []  # spelled like this in the API; empty for posts that are not public
            return "published", str(ids[0]) if ids else "", ""
        if state == "SEND_TO_USER_INBOX":
            return "drafted", "", "open the TikTok app to finish the draft"
        if state == "FAILED":
            return "failed", "", f"TikTok refused the film: {got.get('fail_reason', 'no reason given')}"
        return "processing", "", f"TikTok says {state}"


class InstagramReels(SocialPublisher):
    """Instagram Graph API: REELS container, resumable upload, wait, media_publish. Needs a professional account."""
    name, title = "instagram_reels", "Instagram Reels"
    env = ("FRAMECRAFT_INSTAGRAM_TOKEN", "FRAMECRAFT_INSTAGRAM_USER_ID")
    account_env = "FRAMECRAFT_INSTAGRAM_USER_ID"
    max_s, min_s, max_bytes = 90, 3, 300 * MB
    hosts = ("graph.facebook.com", "rupload.facebook.com")
    public_only = True
    note = "The API accepts Reels up to 15 minutes; this profile stays at 90 s. Needs a professional account and always posts publicly."
    API = "https://graph.facebook.com/v27.0/"

    def text_rows(self, meta):
        text = meta.caption()
        return [_length("caption", text, 2200), Row(check="hashtags", value=len(re.findall(r"#\w", text)), limit="30", ok=len(re.findall(r"#\w", text)) <= 30),
                Row(check="mentions", value=len(re.findall(r"@\w", text)), limit="20", ok=len(re.findall(r"@\w", text)) <= 20)]

    def request(self, meta, f):
        return {"media_type": "REELS", "upload_type": "resumable", "caption": meta.caption(), "thumb_offset": round(meta.cover_s * 1000), "is_ai_generated": meta.made_with_ai}

    def send(self, video, meta, f):
        user = os.environ[self.env[1]]
        if not re.fullmatch(r"\d+", user):
            raise PublishError(f"{self.env[1]} must be a number")
        box = self._call("POST", f"{self.API}{user}/media", body=self.request(meta, f))[2]
        self._note(remote_id=box["id"])
        self._call("POST", box["uri"], {"offset": "0", "file_size": str(f["bytes"])}, video.read_bytes(), auth="OAuth")
        for _ in range(30):
            state = self._call("GET", f"{self.API}{box['id']}?fields=status_code")[2].get("status_code")
            if state == "FINISHED":
                return "published", self._call("POST", f"{self.API}{user}/media_publish", body={"creation_id": box["id"]}, final=True)[2]["id"], ""
            if state in ("ERROR", "EXPIRED"):
                raise PublishError(f"container {state}")
            self._sleep(10)
        raise PublishError("Instagram is still processing the upload; nothing was posted")

    def check(self, remote_id):
        """Only asked after media_publish was sent. A container that is merely FINISHED may still be on its way."""
        state = self._call("GET", f"{self.API}{remote_id}?fields=status_code")[2].get("status_code")
        if state in ("ERROR", "EXPIRED"):
            return "failed", "", f"container {state}"
        return ("published", "", "") if state == "PUBLISHED" else ("unknown", "", f"Instagram says {state}")


class XVideo(SocialPublisher):
    """X API v2: chunked media upload, then a post. OAuth 2.0 user token with tweet.write, users.read and media.write."""
    name, title = "x_video", "X"
    env = ("FRAMECRAFT_X_TOKEN",)
    account_env = "FRAMECRAFT_X_ACCOUNT"
    max_s, fps = 140, (1, 60)
    hosts = ("api.x.com",)
    public_only = True
    note = "X documents a longer limit for some accounts; this profile stays at 140 s. Posts are always public. API access may be paid."
    API = "https://api.x.com/2/"
    CHUNK = 4 * MB

    @staticmethod
    def weight(text: str) -> int:
        """Weighted length: 1 for Latin and common punctuation, 2 for CJK and emoji, 23 for a link."""
        rest, links = re.subn(r"https?://\S+", "", text)
        return 23 * links + sum(1 if (c := ord(x)) <= 4351 or 8192 <= c <= 8205 or 8208 <= c <= 8223 or 8242 <= c <= 8247 else 2 for x in rest)

    def text(self, meta: Meta) -> str:
        """Title and tags. A post has no room for the description; put other wording in overrides."""
        return " ".join([meta.title, *meta.hashtags()])

    def text_rows(self, meta):
        n = self.weight(self.text(meta))
        return [Row(check="post text", value=n, limit="280 weighted characters", ok=n <= 280)]

    def request(self, meta, f):
        return {"text": self.text(meta), "made_with_ai": meta.made_with_ai}

    def send(self, video, meta, f):
        up = self.API + "media/upload"
        media = self._call("POST", f"{up}/initialize", body={"media_type": "video/mp4", "media_category": "tweet_video", "total_bytes": f["bytes"]})[2]["data"]["id"]
        if not re.fullmatch(r"\w+", media):
            raise PublishError("X returned an unusable media id")
        self._note(remote_id=media)
        edge = "framecraft-" + f["sha256"][:32]
        with open(video, "rb") as fh:
            i = 0
            while data := fh.read(self.CHUNK):
                body = (f'--{edge}\r\nContent-Disposition: form-data; name="segment_index"\r\n\r\n{i}\r\n--{edge}\r\n'
                        f'Content-Disposition: form-data; name="media"; filename="chunk"\r\nContent-Type: application/octet-stream\r\n\r\n').encode()
                body += data + f"\r\n--{edge}--\r\n".encode()
                self._call("POST", f"{up}/{media}/append", {"Content-Type": f"multipart/form-data; boundary={edge}"}, body)
                i += 1
        info = self._call("POST", f"{up}/{media}/finalize")[2]["data"].get("processing_info")
        for _ in range(120):
            if not info or info["state"] == "succeeded":
                got = self._call("POST", self.API + "tweets", body={**self.request(meta, f), "media": {"media_ids": [media]}}, final=True)[2]
                self._note(remote_id=got["data"]["id"])
                return "published", got["data"]["id"], ""
            if info["state"] == "failed":
                raise PublishError(f"X could not process the film: {info.get('error')}")
            self._sleep(min(30, info.get("check_after_secs", 5)))
            info = self._call("GET", f"{up}?command=STATUS&media_id={media}")[2]["data"].get("processing_info")
        raise PublishError("X is still processing the upload; nothing was posted")


class PackageOnly(SocialPublisher):
    """Creators upload the package by hand in the platform's own studio."""
    limits: tuple[int, int, int]  # title, description, tags. Seen in the creator tools, not in an API contract, so they only warn

    def text_rows(self, meta):
        title, body, tags = self.limits
        return [_length("title", meta.title, title, "warning"), _length("description", meta.caption(title=False), body, "warning"),
                Row(check="tags", value=len(meta.tags), limit=str(tags), ok=len(meta.tags) <= tags, level="warning")]

    def request(self, meta, f):
        return {"title": meta.title, "description": meta.caption(title=False), "tags": list(meta.tags), "cover": "cover.jpg", "video": "video.mp4"}


class Bilibili(PackageOnly):
    name, title = "bilibili", "Bilibili"
    max_s, max_bytes, limits = 600, 4096 * MB, (80, 250, 10)
    note = "Package only. The official open platform (open.bilibili.com) needs an approved developer, an allow-listed app and a category id. Upload by hand in the creator studio."


class XiaohongshuDouyin(PackageOnly):
    name, title = "xiaohongshu_douyin", "Xiaohongshu / Douyin"
    max_s, max_bytes, limits = 300, 4096 * MB, (20, 1000, 10)
    note = ("Package only. Douyin's open platform (open.douyin.com) needs an app approved for posting, and "
            "no public posting API was found for Xiaohongshu. Upload by hand in each creator studio.")


class YouTubeLongform(YouTubeShorts):
    """YouTube 16:9 long-form profile (up to 12 hours). Not included in --platforms all."""
    name, title = "youtube_longform", "YouTube Longform"
    in_all = False
    max_s = 43200
    max_bytes = 256 * 1024 * MB
    note = "YouTube 16:9 long-form profile up to 12 hours (43200 s). Excluded from --platforms all; select explicitly."

    def precheck(self, f, meta):
        rows = super().precheck(f, meta)
        ratio = f["width"] / f["height"]
        out = []
        for r in rows:
            if r.check == "aspect ratio":
                out.append(Row(check="aspect ratio", value=f"{f['width']}x{f['height']}", limit="16:9", ok=abs(ratio - 16 / 9) < 0.01))
            elif r.check == "resolution":
                out.append(Row(check="resolution", value=f"{f['width']}x{f['height']}", limit="at least 640x360", ok=min(f["width"], f["height"]) >= 360))
            else:
                out.append(r)
        return out


PLATFORMS: dict[str, type[SocialPublisher]] = {c.name: c for c in (YouTubeShorts, TikTok, InstagramReels, XVideo, Bilibili, XiaohongshuDouyin, Postiz)}
EXTRA_PLATFORMS: dict[str, type[SocialPublisher]] = {YouTubeLongform.name: YouTubeLongform}


def all_platforms() -> dict[str, type[SocialPublisher]]:
    """All built-in + plugin platforms, including long-form profiles excluded from --platforms all."""
    plugins.load()
    return {**PLATFORMS, **EXTRA_PLATFORMS}


def pick(names: str | list[str]) -> list[str]:
    """Comma list or "all", which leaves out bridges such as postiz and opt-in long-form targets."""
    available = all_platforms()
    names = [x.strip() for x in names.split(",") if x.strip()] if isinstance(names, str) else list(names)
    names = [n for n, c in PLATFORMS.items() if c.in_all] if names == ["all"] else list(dict.fromkeys(names))
    if not names or (bad := set(names) - available.keys()):
        raise ValueError(f"unknown platforms {sorted(bad) if names else []}; choose from {', '.join(available)}")
    return names
