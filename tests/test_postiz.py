"""The Postiz bridge against a fake server. Approval, limits, receipts and rights for every platform are in test_publish.py."""
import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError
from test_publish import FACTS, META, POSTIZ_URL, TOKEN, FakeWeb, no_tokens_and_no_network, record, send, tokens  # noqa: F401  fixtures

from framecraft.publish import Meta
from framecraft.publish import base as pub
from framecraft.publish.receipts import Receipts

SOON = datetime.now(UTC) + timedelta(days=2)
TWO = META.model_copy(update={"postiz": pub.PostizTarget(channels=[{"id": "ch-1", "type": "youtube"}, {"id": "ch-2", "type": "mastodon", "settings": {"x": 1}}], schedule_at=SOON)})


def server(*states, posts=None):
    rows = [{"id": f"p{i}", "state": s, "error": "too long" if s == "ERROR" else None, "releaseURL": f"https://example.com/{i}"} for i, s in enumerate(states, 1)]
    return FakeWeb(("/integrations", [[{"id": "ch-1", "identifier": "youtube", "disabled": False}, {"id": "ch-2", "identifier": "mastodon", "disabled": False}]]),
                   ("/upload", {"id": "m1", "path": "https://post.example.com/m1.mp4", "status": "ready"}), ("/posts?", {"posts": rows}),
                   ("/posts", posts if posts is not None else [[{"postId": "p1", "integration": "ch-1"}, {"postId": "p2", "integration": "ch-2"}]]))


def test_a_scheduled_post_is_asked_about_and_not_sent_twice(tmp_path, tokens):  # noqa: F811
    web = server()
    r = send("postiz", web, tmp_path, TWO)
    assert r.status == "processing" and r.post_id == "p1,p2" and "will not be sent twice" in r.detail and any("mastodon" in w for w in r.warnings)
    assert [(m, u.removeprefix(POSTIZ_URL)) for m, u, *_ in web.calls] == [("GET", "/integrations"), ("POST", "/upload"), ("POST", "/posts")]
    assert all(h["Authorization"] == TOKEN for _, _, h, _ in web.calls)  # no "Bearer"
    form = web.calls[1][3]
    assert b'name="file"; filename="video.mp4"' in form and len(form) > FACTS["bytes"] and web.calls[1][2]["Content-Type"].startswith("multipart/form-data; boundary=")
    body = json.loads(web.calls[2][3])
    assert body["type"] == "schedule" and datetime.fromisoformat(body["date"]) == SOON.replace(microsecond=0)
    first, second = body["posts"]
    assert first["integration"] == {"id": "ch-1"} and first["value"][0]["image"] == [{"id": "m1", "path": "https://post.example.com/m1.mp4", "thumbnailTimestamp": 1500}]
    assert first["settings"] == {"__type": "youtube", "title": META.title, "type": "public", "selfDeclaredMadeForKids": "no", "made_with_ai": True,
                                 "tags": [{"value": t, "label": t} for t in META.tags]}
    assert second["settings"] == {"__type": "mastodon", "x": 1} and META.title in second["value"][0]["content"]
    for states, want in ((("QUEUE", "QUEUE"), "processing"), (("PUBLISHED", "ERROR"), "unknown"), (("PUBLISHED",), "unknown"), (("PUBLISHED",) * 2, "published"),
                         ((), "already_sent")):
        web = server(*states)
        assert send("postiz", web, tmp_path, TWO).status == want and all(m == "GET" for m, *_ in web.calls)
    assert not any(TOKEN in p.read_text(encoding="utf-8") for f in (tmp_path / "postiz", tmp_path / "state") for p in f.rglob("*.*"))


@pytest.mark.parametrize("change, kind, status", [({"mode": "draft", "privacy": "private"}, "draft", "drafted"), ({}, "now", "processing")])
def test_mode_decides_between_draft_and_post(change, kind, status, tmp_path, tokens):  # noqa: F811
    web = server(posts=[[{"postId": "p1", "integration": "ch-1"}]])
    assert send("postiz", web, tmp_path, META.model_copy(update=change)).status == status and json.loads(web.calls[-1][3])["type"] == kind


def test_a_refused_film_may_be_sent_again(tmp_path, tokens):  # noqa: F811
    assert send("postiz", server(), tmp_path, TWO).status == "processing"
    r = send("postiz", server("ERROR", "ERROR"), tmp_path, TWO)
    assert r.status == "failed" and "too long" in r.detail and send("postiz", server(), tmp_path, TWO).status == "processing"


@pytest.mark.parametrize("use, provenance, status", [("allowed", True, "processing"), ("unknown", True, "blocked"), ("forbidden", True, "blocked"), ("", False, "blocked")])
def test_rights_gate(use, provenance, status, tmp_path, tokens):  # noqa: F811
    web = server()
    r = send("postiz", web, tmp_path, TWO, provenance=record(use) if provenance else None, rights_confirmed=False)
    assert r.status == status and bool(web.calls) is (status != "blocked") and (status != "blocked" or "rights" in r.errors[0] and Receipts().read() == {})


@pytest.mark.parametrize("target, change, check", [
    (None, {}, "channels"),
    ({"channels": [{"id": "a", "type": "mastodon"}]}, {"privacy": "unlisted"}, "privacy"),
    ({"channels": [{"id": "a", "type": "youtube"}], "schedule_at": "2020-01-01T00:00:00Z"}, {}, "schedule_at"),
    ({"channels": [{"id": "a", "type": "youtube", "settings": {"type": "public"}}]}, {}, "youtube settings"),
    ({"channels": [{"id": "a", "type": "x"}]}, {"title": "光" * 150}, "x post text")])
def test_problems_are_found_before_anything_is_sent(target, change, check, tmp_path, tokens):  # noqa: F811
    web, meta = server(), META.model_copy(update={"postiz": target and pub.PostizTarget(**target), **change})
    r = send("postiz", web, tmp_path, meta)
    assert r.status == "blocked" and web.calls == [] and any(e.startswith(check) for e in r.errors), r.errors


@pytest.mark.parametrize("error, status", [(pub.PublishError(f"HTTP 401: {TOKEN}"), "failed"), (pub.PublishError("HTTP 429: slow down"), "failed"),
                                           (pub.OutcomeUnknown("HTTP 502"), "unknown"), ([[]], "unknown")])
def test_errors_of_the_last_request(error, status, tmp_path, tokens):  # noqa: F811
    r = send("postiz", server(posts=error), tmp_path, TWO)
    assert r.status == status and TOKEN not in r.detail
    web = server()
    assert (send("postiz", web, tmp_path, TWO).status == "unknown") is (status == "unknown")  # a lost answer is never sent again by itself


def test_channels_and_address_are_checked_first(tmp_path, tokens, monkeypatch):  # noqa: F811
    def go(web=None, **channel):
        web = web or server()
        return send("postiz", web, tmp_path, META.model_copy(update={"postiz": pub.PostizTarget(channels=[{"id": "ch-1", "type": "youtube", **channel}])})), web

    for channel, text in (({"id": "gone"}, "not connected"), ({"id": "ch-2"}, "is mastodon, not youtube")):
        r, web = go(**channel)
        assert r.status == "failed" and text in r.detail and len(web.calls) == 1
    r, _ = go(FakeWeb(("/integrations", [[{"id": "ch-1", "identifier": "youtube", "disabled": True}]])))
    assert "disabled" in r.detail
    for bad in ("https://post.example.com", "post.example.com/public/v1", "https://user:pw@post.example.com/public/v1"):
        monkeypatch.setenv("POSTIZ_API_URL", bad)
        r, web = go()
        assert r.status == "failed" and "POSTIZ_API_URL" in r.detail and bad not in r.detail and web.calls == []


def test_plain_http_only_for_this_machine(monkeypatch):
    class Opener:
        def open(self, request, timeout):
            raise OSError("closed")

    monkeypatch.setattr(pub.urllib.request, "build_opener", lambda *a: Opener())
    with pytest.raises(pub.OutcomeUnknown):
        pub.https("GET", "http://127.0.0.1:4007/api/public/v1/integrations", {})
    for url in ("http://post.example.com/x", "http://127.0.0.1.example.com/x", "file:///x", "http://localhost@example.com/"):
        with pytest.raises(pub.PublishError, match="https"):
            pub.https("GET", url, {})


def test_meta_without_postiz_is_written_as_before():
    assert "postiz" not in Meta(title="x").model_dump() and "postiz" in META.model_dump()
    for bad in ({"channels": []}, {"channels": [{"id": "a", "type": "x"}] * 2}, {"channels": [{"id": "a", "type": "x"}], "schedule_at": "2027-01-01T00:00:00"}):
        with pytest.raises(ValidationError):
            Meta(title="x", postiz=bad)
