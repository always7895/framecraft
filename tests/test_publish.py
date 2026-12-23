import json

import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError

from framecraft import cli
from framecraft.publish import PLATFORMS, Meta, publish_all
from framecraft.publish import base as pub
from framecraft.publish.platforms import XVideo, pick

TOKEN = "t0ken-for-tests"
FACTS = {"width": 1080, "height": 1920, "fps": 24.0, "cfr": True, "frames": 720, "duration_s": 30.0, "bytes": 25_000_123, "container": "mp4", "codec": "h264",
         "pix_fmt": "yuv420p", "audio_codec": "aac", "sample_rate": 48000, "channels": 2, "sha256": "a" * 64}
META = Meta(title="How light moves", description="A short study.", tags=("light", "motion graphics"), language="en", cover_s=1.5, privacy="public", mode="direct",
            localizations={"zh-Hant": {"title": "光怎麼移動"}}, chapters=({"at_s": 0, "text": "Start"}, {"at_s": 65, "text": "End"}))
DIRECT = [n for n, c in PLATFORMS.items() if c.env]


@pytest.fixture(autouse=True)
def no_tokens_and_no_network(monkeypatch):
    for c in PLATFORMS.values():
        for e in c.env:
            monkeypatch.delenv(e, raising=False)
    monkeypatch.setattr(pub.urllib.request, "build_opener", lambda *a: pytest.fail("a test reached for the network"))


@pytest.fixture
def tokens(monkeypatch):
    for n in DIRECT:
        for e in PLATFORMS[n].env:
            monkeypatch.setenv(e, "17841400000000000" if e.endswith("USER_ID") else TOKEN)


class FakeWeb:
    """Answers by URL part, in order. Records every request."""

    def __init__(self, *answers):
        self.answers, self.calls = answers, []

    def __call__(self, method, url, headers, body=None):
        self.calls.append((method, url, headers, body))
        for part, answer in self.answers:
            if part in url:
                if isinstance(answer, Exception):
                    raise answer
                head, data = answer if isinstance(answer, tuple) else ({}, answer)
                return 200, head, json.dumps(data).encode()
        raise AssertionError(f"unexpected request {url}")


ok = {"error": {"code": "ok"}}
WEB = {
    "youtube_shorts": [("upload_id=1", {"id": "yt1"}), ("uploadType=resumable", ({"location": "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=1"}, {}))],
    "tiktok": [("creator_info", {**ok, "data": {"privacy_level_options": ["PUBLIC_TO_EVERYONE"], "max_video_post_duration_sec": 60}}),
               ("video/init/", {**ok, "data": {"publish_id": "tt1", "upload_url": "https://open-upload.tiktokapis.com/video/?id=1"}}), ("open-upload", {})],
    "instagram_reels": [("/media_publish", {"id": "ig1"}), ("rupload", {"success": True}), ("status_code", {"status_code": "FINISHED"}),
                        ("/media", {"id": "77", "uri": "https://rupload.facebook.com/ig-api-upload/v27.0/77"})],
    "x_video": [("initialize", {"data": {"id": "9"}}), ("append", {}), ("finalize", {"data": {"processing_info": {"state": "pending", "check_after_secs": 1}}}),
                ("command=STATUS", {"data": {"processing_info": {"state": "succeeded"}}}), ("tweets", {"data": {"id": "x1"}})],
}


def send(name, web, tmp_path, meta=META, **kw):
    film = tmp_path / "film.mp4"
    film.write_bytes(b"0" * FACTS["bytes"])
    return PLATFORMS[name](http=web, sleep=lambda s: None).publish(film, meta, tmp_path / name, f=FACTS, **{"approve_publish": True, **kw})


# ---------- checks ----------
@pytest.mark.parametrize("name", PLATFORMS)
def test_a_good_film_passes_every_platform(name):
    assert [r for r in PLATFORMS[name]().precheck(FACTS, META) if not r.ok] == []


@pytest.mark.parametrize("name", PLATFORMS)
@pytest.mark.parametrize("change, check", [
    ({"width": 1920, "height": 1080}, "aspect ratio"), ({"width": 270, "height": 480}, "resolution"), ({"duration_s": 5000}, "duration"),
    ({"codec": "vp9"}, "video codec"),
    ({"audio_codec": "", "channels": 0}, "audio"), ({"cfr": False}, "frame rate"), ({"container": "mov"}, "container"),
    ({"bytes": 10**11}, "file size"), ({"duration_s": 1.2}, "cover time")])
def test_each_film_defect_is_named(name, change, check):
    assert check in [r.check for r in PLATFORMS[name]().precheck({**FACTS, **change}, META) if not r.ok and r.level == "error"]


@pytest.mark.parametrize("name, seconds, good", [("youtube_shorts", 60, True), ("youtube_shorts", 60.1, False), ("instagram_reels", 90, True), ("instagram_reels", 91, False),
                                                 ("instagram_reels", 2, False), ("x_video", 140, True), ("x_video", 141, False)])
def test_duration_limits(name, seconds, good):
    assert next(r.ok for r in PLATFORMS[name]().precheck({**FACTS, "duration_s": seconds}, META) if r.check == "duration") is good


@pytest.mark.parametrize("name, change, check", [
    ("youtube_shorts", {"title": "x" * 101}, "title"), ("youtube_shorts", {"title": "a < b"}, "characters"),
    ("youtube_shorts", {"tags": ("y" * 251, "z" * 251)}, "tags"),
    ("tiktok", {"description": "光" * 2200}, "caption"), ("instagram_reels", {"tags": tuple(f"t{i}" for i in range(31))}, "hashtags"),
    ("x_video", {"title": "光" * 150}, "post text")])
def test_text_limits(name, change, check):
    meta = META.model_copy(update=change)
    assert check in [r.check for r in PLATFORMS[name]().precheck(FACTS, meta) if not r.ok and r.level == "error"]


def test_x_weights_cjk_links_and_latin():
    assert XVideo.weight("abc") == 3 and XVideo.weight("光影") == 4 and XVideo.weight("see https://example.com/a/very/long/path/that/goes/on") == 4 + 23


def test_creator_tool_limits_only_warn(tmp_path):
    r = send("xiaohongshu_douyin", None, tmp_path, META.model_copy(update={"title": "x" * 40}))
    assert r.status == "package_only" and r.errors == () and "title" in r.warnings[0]


def test_meta_defaults_are_safe_and_typos_are_errors():
    m = Meta(title="x")
    assert (m.privacy, m.mode, m.made_with_ai) == ("private", "draft", True)
    for bad in ({"title": "x", "overrides": {"myspace": {}}}, {"title": "x", "privcy": "public"}, {"title": ""}):
        with pytest.raises(ValidationError):
            Meta(**bad)
    assert Meta(title="x", overrides={"tiktok": {"title": "y"}}).on("tiktok").title == "y" and META.timestamps() == "00:00 Start\n01:05 End"
    assert pick("all") == list(PLATFORMS) and pick("tiktok, tiktok") == ["tiktok"]
    for bad in ("", "tiktok,myspace"):
        with pytest.raises(ValueError, match="choose from"):
            pick(bad)


# ---------- the approval gate ----------
@pytest.mark.parametrize("name", PLATFORMS)
@pytest.mark.parametrize("flags", [{"approve_publish": False}, {"approve_publish": True, "dry_run": True}, {"approve_publish": False, "dry_run": False}])
def test_nothing_is_sent_without_approval(name, flags, tmp_path, tokens):
    web = FakeWeb()
    r = send(name, web, tmp_path, **flags)
    assert r.status == "dry_run" and web.calls == [] and not (tmp_path / name / "receipt.json").exists()
    assert {p.name for p in (tmp_path / name).iterdir()} == {"post.json", "post.md", "precheck.json"}


@pytest.mark.parametrize("name", PLATFORMS)
def test_approval_without_a_token_falls_back_to_the_package(name, tmp_path):
    web = FakeWeb()
    r = send(name, web, tmp_path)
    assert r.status == "package_only" and web.calls == []
    assert not PLATFORMS[name].env or PLATFORMS[name].env[0] in r.detail


@pytest.mark.parametrize("name", DIRECT)
def test_a_film_that_fails_the_checks_is_never_sent(name, tmp_path, tokens):
    web = FakeWeb()
    r = send(name, web, tmp_path, META.model_copy(update={"title": "x" * 3000}))
    assert r.status == "blocked" and web.calls == []


@pytest.mark.parametrize("name", ["instagram_reels", "x_video"])
def test_public_only_platforms_need_public_in_writing(name, tmp_path, tokens):
    web = FakeWeb()
    r = send(name, web, tmp_path, META.model_copy(update={"privacy": "private"}))
    assert r.status == "blocked" and "public" in r.detail and web.calls == []


# ---------- sending, against fake servers ----------
@pytest.mark.parametrize("name, post_id", [("youtube_shorts", "yt1"), ("tiktok", "tt1"), ("instagram_reels", "ig1"), ("x_video", "x1")])
def test_approved_send_and_no_second_post(name, post_id, tmp_path, tokens):
    web = FakeWeb(*WEB[name])
    r = send(name, web, tmp_path)
    assert (r.status, r.post_id) == ("published", post_id), r.detail
    assert all(u.startswith("https://") for _, u, *_ in web.calls)
    assert not any(TOKEN in p.read_text(encoding="utf-8") for p in (tmp_path / name).iterdir())
    n = len(web.calls)
    assert send(name, web, tmp_path).status == "already_sent" and len(web.calls) == n


def test_request_shapes(tmp_path, tokens):
    web = FakeWeb(*WEB["youtube_shorts"])
    send("youtube_shorts", web, tmp_path)
    body = json.loads(web.calls[0][3])
    assert body["status"] == {"privacyStatus": "public", "selfDeclaredMadeForKids": False, "containsSyntheticMedia": True}
    assert body["localizations"]["zh-Hant"] == {"title": "光怎麼移動", "description": "A short study."} and "localizations" in web.calls[0][1]
    assert web.calls[0][2]["X-Upload-Content-Length"] == str(FACTS["bytes"])

    web = FakeWeb(*WEB["tiktok"])
    send("tiktok", web, tmp_path)
    info = json.loads(web.calls[1][3])
    assert info["source_info"] == {"source": "FILE_UPLOAD", "video_size": 25_000_123, "chunk_size": 10_000_000, "total_chunk_count": 2}
    assert info["post_info"]["privacy_level"] == "PUBLIC_TO_EVERYONE" and info["post_info"]["video_cover_timestamp_ms"] == 1500
    puts = [c for c in web.calls if c[0] == "PUT"]
    assert [c[2]["Content-Range"] for c in puts] == ["bytes 0-9999999/25000123", "bytes 10000000-25000122/25000123"]
    assert all("Authorization" not in c[2] for c in puts) and sum(len(c[3]) for c in puts) == FACTS["bytes"]

    web = FakeWeb(*WEB["instagram_reels"])
    send("instagram_reels", web, tmp_path)
    assert json.loads(web.calls[0][3])["thumb_offset"] == 1500 and web.calls[1][2]["Authorization"] == f"OAuth {TOKEN}" and web.calls[1][2]["file_size"] == "25000123"

    web = FakeWeb(*WEB["x_video"])
    send("x_video", web, tmp_path)
    chunks = [c for c in web.calls if "append" in c[1]]
    assert len(chunks) == 6 and all(len(c[3]) < 5 * 1024**2 for c in chunks)
    assert json.loads(web.calls[-1][3])["media"] == {"media_ids": ["9"]}


def test_tiktok_draft_uses_the_inbox(tmp_path, tokens):
    web = FakeWeb(*WEB["tiktok"])
    r = send("tiktok", web, tmp_path, META.model_copy(update={"mode": "draft", "privacy": "private"}))
    assert r.status == "drafted" and "/inbox/video/init/" in web.calls[0][1] and "post_info" not in json.loads(web.calls[0][3])


def test_tiktok_respects_the_account(tmp_path, tokens):
    web = FakeWeb(("creator_info", {**ok, "data": {"privacy_level_options": ["SELF_ONLY"], "max_video_post_duration_sec": 60}}))
    r = send("tiktok", web, tmp_path)
    assert r.status == "failed" and "SELF_ONLY" in r.detail and len(web.calls) == 1


def test_errors_hide_the_token_and_a_lost_answer_blocks_a_retry(tmp_path, tokens):
    r = send("x_video", FakeWeb(("initialize", pub.PublishError(f"HTTP 401: bad token {TOKEN}"))), tmp_path)
    assert r.status == "failed" and TOKEN not in r.detail and "***" in r.detail
    lost = [(k, pub.OutcomeUnknown("connection failed") if k == "tweets" else v) for k, v in WEB["x_video"]]
    assert send("x_video", FakeWeb(*lost), tmp_path).status == "unknown"  # a plain failure before may be retried
    assert send("x_video", FakeWeb(*WEB["x_video"]), tmp_path).status == "already_sent"


@pytest.mark.parametrize("address", ["https://evil.example.com/x", "https://www.googleapis.com.evil.example.com/x", ""])
def test_film_and_token_only_go_to_known_hosts(address, tmp_path, tokens):
    web = FakeWeb(("uploadType=resumable", ({"location": address}, {})))
    r = send("youtube_shorts", web, tmp_path)
    assert r.status == "failed" and "refused to contact" in r.detail and len(web.calls) == 1


def test_plain_http_is_refused():
    with pytest.raises(pub.PublishError, match="https"):
        pub.https("GET", "http://example.com", {})


# ---------- package and command ----------
@needs_ffmpeg
def test_package_and_cli(make_video, tmp_path, capsys):
    film = make_video(moving(30, 540, 960), audio="sine=frequency=300")
    meta = tmp_path / "meta.json"
    text = {"title": "光怎麼移動", "tags": ["光影"], "cover_s": 0.5, "localizations": {"en": {"title": "How light moves"}}}
    meta.write_text(json.dumps(text, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "發布"
    args = ["publish", "--video", str(film), "--meta", str(meta), "--out", str(out)]
    assert cli.main([*args, "--platforms", "youtube_shorts,tiktok,bilibili"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in rows] == ["dry_run"] * 3
    assert {p.name for p in out.iterdir()} == {"video.mp4", "cover.jpg", "manifest.json", "youtube_shorts", "tiktok", "bilibili"}
    assert (out / "video.mp4").read_bytes() == film.read_bytes() and json.loads((out / "manifest.json").read_text(encoding="utf-8"))["cover"]["frame"] == 12
    sheet = (out / "bilibili/post.md").read_text(encoding="utf-8")
    assert "How light moves" in sheet and "#光影" in sheet and "| duration |" in sheet
    assert cli.main([*args, "--platforms", "instagram_reels", "--approve-publish"]) == 1  # shorter than 3 s
    assert "duration" in capsys.readouterr().out
    assert cli.main([*args, "--platforms", "youtube_shorts", "--approve-publish"]) == 0 and "FRAMECRAFT_YOUTUBE_TOKEN" in capsys.readouterr().out
    assert cli.main([*args, "--platforms", "myspace"]) == 1
    with pytest.raises(SystemExit):
        cli.main([*args, "--dry-run", "--approve-publish"])


@needs_ffmpeg
def test_one_failing_platform_does_not_stop_the_others(make_video, tmp_path, tokens):
    film = make_video(moving(30, 540, 960), audio="sine=frequency=300")

    def adapter(name, web):
        return lambda: PLATFORMS[name](http=web, sleep=lambda s: None)

    fakes = {"x_video": adapter("x_video", FakeWeb(("initialize", pub.PublishError("HTTP 403: no access")))), "tiktok": adapter("tiktok", FakeWeb(*WEB["tiktok"]))}
    r = publish_all(film, META.model_copy(update={"cover_s": 0}), tmp_path / "p", ["x_video", "tiktok"], approve_publish=True, publishers=fakes)
    assert [x.status for x in r] == ["failed", "published"]
