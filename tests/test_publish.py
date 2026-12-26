import json
import subprocess
import sys
import threading
import time

import pytest
from conftest import ROOT, moving, needs_ffmpeg
from pydantic import ValidationError

from reelforge import cli
from reelforge.publish import PLATFORMS, Meta, publish_all
from reelforge.publish import base as pub
from reelforge.publish.platforms import XVideo, pick
from reelforge.publish.receipts import Book, Receipts
from reelforge.schema.provenance import Provenance

TOKEN = "t0ken-for-tests"
FACTS = {"width": 1080, "height": 1920, "fps": 24.0, "cfr": True, "frames": 720, "duration_s": 30.0, "bytes": 25_000_123, "container": "mp4", "codec": "h264",
         "pix_fmt": "yuv420p", "audio_codec": "aac", "sample_rate": 48000, "channels": 2, "sha256": "a" * 64}
META = Meta(title="How light moves", description="A short study.", tags=("light", "motion graphics"), language="en", cover_s=1.5, privacy="public", mode="direct",
            localizations={"zh-Hant": {"title": "光怎麼移動"}}, chapters=({"at_s": 0, "text": "Start"}, {"at_s": 65, "text": "End"}),
            postiz={"channels": [{"id": "ch-1", "type": "youtube"}]})
DIRECT = [n for n, c in PLATFORMS.items() if c.env]
POSTIZ_URL = "https://post.example.com/api/public/v1"


@pytest.fixture(autouse=True)
def no_tokens_and_no_network(monkeypatch):
    for c in PLATFORMS.values():
        for e in (*c.env, *getattr(c, "refresh_env", ()), c.account_env):
            monkeypatch.delenv(e or "UNUSED", raising=False)
    monkeypatch.setattr(pub.urllib.request, "build_opener", lambda *a: pytest.fail("a test reached for the network"))


@pytest.fixture
def tokens(monkeypatch):
    for n in DIRECT:
        for e in PLATFORMS[n].env:
            monkeypatch.setenv(e, "17841400000000000" if e.endswith("USER_ID") else POSTIZ_URL if e.endswith("URL") else TOKEN)


class FakeWeb:
    """Answers by URL part, in order. A list is used up one by one, its last entry stays. Records every request."""

    def __init__(self, *answers):
        self.answers, self.calls = answers, []

    def __call__(self, method, url, headers, body=None):
        self.calls.append((method, url, headers, body))
        for part, answer in self.answers:
            if part in url:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, BaseException):
                    raise answer
                head, data = answer if isinstance(answer, tuple) else ({}, answer)
                return 200, head, json.dumps(data).encode()
        raise AssertionError(f"unexpected request {url}")


ok = {"error": {"code": "ok"}}
WEB = {
    "youtube_shorts": [("upload_id=1", {"id": "yt1"}), ("uploadType=resumable", ({"location": "https://www.googleapis.com/upload/youtube/v3/videos?upload_id=1"}, {}))],
    "tiktok": [("creator_info", {**ok, "data": {"privacy_level_options": ["PUBLIC_TO_EVERYONE"], "max_video_post_duration_sec": 60}}),
               ("video/init/", {**ok, "data": {"publish_id": "tt1", "upload_url": "https://open-upload.tiktokapis.com/video/?id=1"}}), ("open-upload", {}),
               ("status/fetch", {**ok, "data": {"status": "PUBLISH_COMPLETE", "publicaly_available_post_id": [71]}})],
    "instagram_reels": [("/media_publish", {"id": "ig1"}), ("rupload", {"success": True}), ("status_code", {"status_code": "FINISHED"}),
                        ("/media", {"id": "77", "uri": "https://rupload.facebook.com/ig-api-upload/v27.0/77"})],
    "x_video": [("initialize", {"data": {"id": "9"}}), ("append", {}), ("finalize", {"data": {"processing_info": {"state": "pending", "check_after_secs": 1}}}),
                ("command=STATUS", {"data": {"processing_info": {"state": "succeeded"}}}), ("tweets", {"data": {"id": "x1"}})],
}


def send(name, web, tmp_path, meta=META, **kw):
    film = tmp_path / "film.mp4"
    film.write_bytes(b"0" * FACTS["bytes"])
    return PLATFORMS[name](http=web, sleep=lambda s: None).publish(film, meta, tmp_path / name, f=FACTS, **{"approve_publish": True, "rights_confirmed": True, **kw})


def tiktok(*states):
    """The TikTok server with these answers to status/fetch."""
    return FakeWeb(*WEB["tiktok"][:-1], ("status/fetch", [x if isinstance(x, BaseException) else {**ok, "data": {"status": x, "fail_reason": "bad_video"}} for x in states]))


# ---------- checks ----------
@pytest.mark.parametrize("name", PLATFORMS)
def test_a_good_film_passes_every_platform(name):
    assert [r for r in PLATFORMS[name]().precheck(FACTS, META) if not r.ok] == []


@pytest.mark.parametrize("name", PLATFORMS)
@pytest.mark.parametrize("change, check", [
    ({"width": 1200, "height": 500}, "aspect ratio"), ({"width": 270, "height": 480}, "resolution"), ({"duration_s": 5000}, "duration"),
    ({"codec": "vp9"}, "video codec"),
    ({"audio_codec": "", "channels": 0}, "audio"), ({"cfr": False}, "frame rate"), ({"container": "mov"}, "container"),
    ({"bytes": 10**11}, "file size"), ({"duration_s": 1.2}, "cover time")])
def test_each_film_defect_is_named(name, change, check):
    assert check in [r.check for r in PLATFORMS[name]().precheck({**FACTS, **change}, META) if not r.ok and r.level == "error"]


@pytest.mark.parametrize("name", ["youtube_shorts", "tiktok", "instagram_reels"])
@pytest.mark.parametrize("size", [(1920, 1080), (1080, 1080)])
def test_vertical_only_platforms_reject_landscape_and_square(name, size):
    w, h = size
    bad = [r.check for r in PLATFORMS[name]().precheck({**FACTS, "width": w, "height": h}, META) if not r.ok and r.level == "error"]
    assert "aspect ratio" in bad


@pytest.mark.parametrize("name", ["x_video", "bilibili", "xiaohongshu_douyin"])
@pytest.mark.parametrize("size", [(1080, 1920), (1920, 1080), (1080, 1080)])
def test_multi_aspect_platforms_accept_916_169_and_11(name, size):
    w, h = size
    bad = [r.check for r in PLATFORMS[name]().precheck({**FACTS, "width": w, "height": h}, META) if not r.ok and r.level == "error"]
    assert "aspect ratio" not in bad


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
    assert pick("all") == [n for n in PLATFORMS if n != "postiz"] and pick("tiktok, tiktok") == ["tiktok"]
    for bad in ("", "tiktok,myspace"):
        with pytest.raises(ValueError, match="choose from"):
            pick(bad)


# ---------- the approval gate ----------
@pytest.mark.parametrize("name", PLATFORMS)
@pytest.mark.parametrize("flags", [{"approve_publish": False}, {"approve_publish": True, "dry_run": True}, {"approve_publish": False, "dry_run": False}])
def test_nothing_is_sent_without_approval(name, flags, tmp_path, tokens):
    web = FakeWeb()
    r = send(name, web, tmp_path, **flags)
    assert r.status == "dry_run" and web.calls == [] and Receipts().read() == {}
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
@pytest.mark.parametrize("name, post_id", [("youtube_shorts", "yt1"), ("tiktok", "71"), ("instagram_reels", "ig1"), ("x_video", "x1")])
def test_approved_send_and_no_second_post(name, post_id, tmp_path, tokens):
    web = FakeWeb(*WEB[name])
    r = send(name, web, tmp_path)
    assert (r.status, r.post_id) == ("published", post_id), r.detail
    assert all(u.startswith("https://") for _, u, *_ in web.calls)
    assert not any(TOKEN in p.read_text(encoding="utf-8") for f in (tmp_path / name, tmp_path / "state") for p in f.rglob("*.*"))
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
    web = tiktok("PROCESSING_UPLOAD", "SEND_TO_USER_INBOX")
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
    web = FakeWeb(*WEB["x_video"])
    assert send("x_video", web, tmp_path).status == "unknown" and web.calls == []  # still open, so it is neither sent again nor called done


@pytest.mark.parametrize("address", ["https://evil.example.com/x", "https://www.googleapis.com.evil.example.com/x", ""])
def test_film_and_token_only_go_to_known_hosts(address, tmp_path, tokens):
    web = FakeWeb(("uploadType=resumable", ({"location": address}, {})))
    r = send("youtube_shorts", web, tmp_path)
    assert r.status == "failed" and "refused to contact" in r.detail and len(web.calls) == 1


def test_plain_http_is_refused():
    with pytest.raises(pub.PublishError, match="https"):
        pub.https("GET", "http://example.com", {})


# ---------- TikTok: an upload is not a post ----------
def test_tiktok_is_published_only_when_tiktok_says_so(tmp_path, tokens):
    web = tiktok("PROCESSING_UPLOAD", pub.PublishError("HTTP 429"), pub.OutcomeUnknown("connection failed"), "PUBLISH_COMPLETE")
    r = send("tiktok", web, tmp_path)
    asked = [json.loads(b) for _, u, _, b in web.calls if "status/fetch" in u]
    assert r.status == "published" and asked == [{"publish_id": "tt1"}] * 4 and r.remote_id == "tt1"


def test_tiktok_refusal_after_the_upload_is_a_failure(tmp_path, tokens):
    r = send("tiktok", tiktok("PROCESSING_UPLOAD", "FAILED"), tmp_path)
    assert r.status == "failed" and "bad_video" in r.detail
    assert send("tiktok", tiktok("PUBLISH_COMPLETE"), tmp_path).status == "published"  # a refused film may be sent again


def test_tiktok_timeout_is_processing_and_the_next_run_only_asks(tmp_path, tokens):
    r = send("tiktok", tiktok("PROCESSING_DOWNLOAD"), tmp_path)
    assert (r.status, r.remote_id, r.post_id) == ("processing", "tt1", "")
    for state, want in (("PROCESSING_DOWNLOAD", "processing"), ("PUBLISH_COMPLETE", "published"), ("PUBLISH_COMPLETE", "already_sent")):
        web = tiktok(state)
        assert send("tiktok", web, tmp_path).status == want
        assert all("status/fetch" in u for _, u, *_ in web.calls)


# ---------- YouTube refresh token ----------
def test_youtube_exchanges_the_refresh_token(tmp_path, monkeypatch):
    for e, v in (("YOUTUBE_REFRESH_TOKEN", "refresh-secret"), ("YOUTUBE_CLIENT_ID", "client"), ("YOUTUBE_CLIENT_SECRET", "client-secret")):
        assert send("youtube_shorts", FakeWeb(), tmp_path).status == "package_only"
        monkeypatch.setenv(e, v)
    web = FakeWeb(("oauth2", {"access_token": "fresh-access"}), *WEB["youtube_shorts"])
    assert send("youtube_shorts", web, tmp_path).status == "published"
    (method, url, head, body), *rest = web.calls
    assert (method, url) == ("POST", "https://oauth2.googleapis.com/token") and "Authorization" not in head and b"grant_type=refresh_token" in body
    assert [c[2]["Authorization"] for c in rest] == ["Bearer fresh-access"] * 2
    bad = FakeWeb(("oauth2", {"access_token": "fresh-access"}), ("uploadType", pub.PublishError("HTTP 401: fresh-access refresh-secret client-secret")))
    r = send("youtube_shorts", bad, tmp_path, force_republish=True)
    assert r.status == "failed" and "secret" not in r.detail and "fresh" not in r.detail
    assert not any(x in (tmp_path / "state/receipts.json").read_text(encoding="utf-8") for x in ("fresh-access", "secret"))


# ---------- receipts ----------
def test_receipts_belong_to_the_user_not_to_the_folder(tmp_path, tokens):
    assert send("tiktok", FakeWeb(*WEB["tiktok"]), tmp_path).status == "published"
    (tmp_path / "other").mkdir()
    web = FakeWeb(*WEB["tiktok"])
    assert send("tiktok", web, tmp_path / "other").status == "already_sent" and web.calls == []
    assert list(Receipts().read()) == [f"tiktok:default:{'a' * 64}"]
    assert json.loads((tmp_path / "state/receipts.json").read_text(encoding="utf-8"))["schema_version"] == 1


def test_another_account_may_post_the_same_film(tmp_path, tokens, monkeypatch):
    assert send("tiktok", FakeWeb(*WEB["tiktok"]), tmp_path).status == "published"
    monkeypatch.setenv("REELFORGE_TIKTOK_ACCOUNT", "second")
    assert send("tiktok", FakeWeb(*WEB["tiktok"]), tmp_path).status == "published"
    assert {r.account_id for r in Receipts().read().values()} == {"default", "second"}


def test_a_new_encode_of_the_same_brief_and_variant_is_not_posted(tmp_path, tokens, monkeypatch):
    def go(sha, variant="A", **kw):
        monkeypatch.setitem(FACTS, "sha256", sha * 64)
        return send("tiktok", FakeWeb(*WEB["tiktok"]), tmp_path, brief_id="film", variant=variant, **kw).status

    assert [go("a"), go("b"), go("c", "B"), go("b", force_republish=True)] == ["published", "already_sent", "published", "published"]
    assert go("a", force_republish=True) == "published" and Receipts().read()[f"tiktok:default:{'a' * 64}"].earlier == ("71",)


def test_parallel_runs_post_once(tmp_path, tokens):
    film = tmp_path / "film.mp4"
    film.write_bytes(b"0" * FACTS["bytes"])
    begin, got, webs = threading.Barrier(6), [], []

    class Slow(FakeWeb):
        def __call__(self, *a):
            time.sleep(0.05)
            return super().__call__(*a)

    def run(i):
        web = Slow(*WEB["tiktok"])
        webs.append(web)
        begin.wait()
        # every second one is another encode of the same brief
        facts = {**FACTS, "sha256": "ab"[i % 2] * 64}
        got.append(PLATFORMS["tiktok"](http=web, sleep=lambda s: None).publish(film, META, tmp_path / str(i), f=facts, approve_publish=True, rights_confirmed=True,
                                                                              brief_id="film", variant="A").status)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == ["already_sent"] * 5 + ["published"] and sum(bool(w.calls) for w in webs) == 1


def test_the_lock_works_between_processes_and_ends_with_the_process(tmp_path):
    code = "import sys, time; from reelforge.publish.receipts import Receipts\nwith Receipts().sending('k') as got: print(got, flush=True); time.sleep(60)"
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, cwd=ROOT)
    try:
        assert p.stdout.readline().strip() == b"True"
        with Receipts().sending("k") as mine:
            assert mine is False
    finally:
        p.kill()
        p.wait()
        p.stdout.close()
    for _ in range(100):  # the system may need a moment to clean up after a killed process
        with Receipts().sending("k") as mine:
            if mine:
                return
        time.sleep(0.05)
    pytest.fail("the lock outlived its process")


class Crash(BaseException):
    """The process dies here; nothing in the program may catch it."""


def test_after_a_crash_before_the_last_request_the_film_is_sent_again(tmp_path, tokens):
    with pytest.raises(Crash):
        send("x_video", FakeWeb(("initialize", {"data": {"id": "9"}}), ("append", Crash())), tmp_path)
    (r,) = Receipts().read().values()
    assert (r.status, r.remote_id, r.final_sent) == ("sending", "9", False)
    assert send("x_video", FakeWeb(*WEB["x_video"]), tmp_path).status == "published"


def test_after_a_crash_behind_the_last_request_the_platform_is_asked(tmp_path, tokens):
    with pytest.raises(Crash):
        send("tiktok", tiktok(Crash()), tmp_path)
    (r,) = Receipts().read().values()
    assert (r.status, r.remote_id, r.final_sent) == ("sending", "tt1", True)
    web = tiktok("PUBLISH_COMPLETE")
    assert send("tiktok", web, tmp_path).status == "published" and len(web.calls) == 1

    with pytest.raises(Crash):
        send("instagram_reels", FakeWeb(("/media_publish", Crash()), *WEB["instagram_reels"][1:]), tmp_path)
    web = FakeWeb(("status_code", [{"status_code": "FINISHED"}, {"status_code": "PUBLISHED"}]))
    assert [send("instagram_reels", web, tmp_path).status for _ in range(2)] == ["unknown", "published"]

    with pytest.raises(Crash):
        send("x_video", FakeWeb(*WEB["x_video"][:-1], ("tweets", Crash())), tmp_path)
    r = send("x_video", FakeWeb(), tmp_path)  # X cannot tell, so a person has to look
    assert r.status == "unknown" and "look at the account" in r.detail


def test_a_receipt_file_from_a_newer_version_stops_everything(tmp_path, tokens):
    (tmp_path / "state").mkdir()
    (tmp_path / "state/receipts.json").write_text('{"schema_version": 2, "receipts": {}}', encoding="utf-8")
    web = FakeWeb(*WEB["tiktok"])
    with pytest.raises(ValidationError, match="newer than 1"):
        send("tiktok", web, tmp_path)
    assert web.calls == [] and Book().schema_version == 1


# ---------- rights ----------
def record(use, intended="commercial"):
    asset = {"role": "clip", "origin": "provided", "sha256": "c" * 64, "asset_id": "stock", "commercial_use": use}
    film = {"role": "film", "origin": "assembled", "sha256": FACTS["sha256"], "asset_id": "film-A", "commercial_use": "allowed", "parents": ["stock"]}
    return Provenance(intended_use=intended, assets=[asset, film])


@pytest.mark.parametrize("use, intended, status", [
    ("allowed", "commercial", "published"), ("unknown", "commercial", "blocked"), ("forbidden", "commercial", "blocked"), ("unknown", "noncommercial", "published")])
def test_a_commercial_film_needs_every_asset_cleared(use, intended, status, tmp_path, tokens):
    web = FakeWeb(*WEB["tiktok"])
    r = send("tiktok", web, tmp_path, provenance=record(use, intended))  # confirming by hand does not beat the record
    assert r.status == status and (status == "published" or web.calls == [] and f"stock: commercial use {use}" in r.errors[0])


def test_sending_without_any_record_needs_a_word_from_a_person(tmp_path, tokens):
    web = FakeWeb(*WEB["tiktok"])
    assert send("tiktok", web, tmp_path, rights_confirmed=False).status == "blocked" and web.calls == []
    assert send("tiktok", web, tmp_path, rights_confirmed=False, approve_publish=False).status == "dry_run"
    other = record("allowed").model_copy(update={"assets": ()})
    assert "not listed" in send("tiktok", web, tmp_path, provenance=other).errors[0]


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
    assert cli.main([*args, "--platforms", "youtube_shorts", "--approve-publish"]) == 1 and "no provenance.json" in capsys.readouterr().out
    assert cli.main([*args, "--platforms", "youtube_shorts", "--approve-publish", "--confirm-rights"]) == 0 and "REELFORGE_YOUTUBE_TOKEN" in capsys.readouterr().out
    assert cli.main([*args, "--platforms", "myspace"]) == 1
    with pytest.raises(SystemExit):
        cli.main([*args, "--dry-run", "--approve-publish"])


@needs_ffmpeg
def test_one_failing_platform_does_not_stop_the_others(make_video, tmp_path, tokens):
    film = make_video(moving(30, 540, 960), audio="sine=frequency=300")

    def adapter(name, web):
        return lambda: PLATFORMS[name](http=web, sleep=lambda s: None)

    fakes = {"x_video": adapter("x_video", FakeWeb(("initialize", pub.PublishError("HTTP 403: no access")))), "tiktok": adapter("tiktok", FakeWeb(*WEB["tiktok"]))}
    r = publish_all(film, META.model_copy(update={"cover_s": 0}), tmp_path / "p", ["x_video", "tiktok"], approve_publish=True, rights_confirmed=True, publishers=fakes)
    assert [x.status for x in r] == ["failed", "published"]


@needs_ffmpeg
def test_only_the_expected_film_is_sent(make_video, tmp_path):
    film, asked = make_video(moving(30, 540, 960), audio="sine=frequency=300"), []
    with pytest.raises(ValueError, match="not the film that was approved"):
        publish_all(film, META, tmp_path / "p", ["tiktok"], approve_publish=True, rights_confirmed=True, publishers={"tiktok": lambda: asked.append(1)}, expected_sha256="0" * 64)
    assert asked == []
