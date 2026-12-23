"""Pexels and Pixabay against a fake web. No test here reaches the network."""
import email.message
import io
import json
import urllib.error

import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import needs_font
from test_autopilot import brief

from framecraft.media import sha256_file
from framecraft.pipeline.autopilot import Autopilot
from framecraft.sources import stock

KEY = "k3y-of-the-test"


class Web:
    """Answers by URL part: bytes, or a list of bytes and exceptions that is used up; its last entry stays."""

    def __init__(self, **answers):
        self.answers, self.calls, self.slept = answers, [], []

    def __call__(self, request, timeout):
        self.calls.append(request)
        for part, answer in self.answers.items():
            if part in request.full_url:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, BaseException):
                    raise answer
                r = io.BytesIO(answer)
                r.headers = {"Content-Length": str(len(answer))}
                return r
        raise AssertionError("unexpected request")

    def fetch(self, *a, **kw):
        return stock.fetch(*a, sleep=self.slept.append, **kw)


def error(code, **headers):
    m = email.message.Message()
    for k, v in headers.items():
        m[k.replace("_", "-")] = v
    return urllib.error.HTTPError(f"https://x.example.com/?key={KEY}", code, "no", m, io.BytesIO(b""))


def pexels(*clips):
    return json.dumps({"videos": [{"id": i, "url": f"https://www.pexels.com/video/{i}/", "duration": s, "user": {"name": f"Maker {i}"}, "video_files": [
        {"file_type": "video/mp4", "width": w, "height": h, "link": f"https://videos.pexels.com/video-files/{i}/{w}.mp4"} for w, h in sizes]} for i, s, sizes in clips]}).encode()


def pixabay(*clips):
    return json.dumps({"hits": [{"id": i, "pageURL": f"https://pixabay.com/videos/id-{i}/", "duration": s, "user": f"maker{i}", "videos": {
        "large": {"url": "", "width": 0, "height": 0}, "medium": {"url": f"https://cdn.pixabay.com/video/{i}.mp4", "width": w, "height": h}}} for i, s, (w, h) in clips]}).encode()


TALL = [(540, 960), (1080, 1920), (2160, 3840)]


@pytest.fixture
def web(monkeypatch, make_video):
    monkeypatch.setenv("PEXELS_API_KEY", KEY)
    clip = make_video(moving(60, 540, 960), fps=30).read_bytes()
    w = Web(**{"api.pexels.com": pexels((1, 9, [(1920, 1080)]), (2, 2, TALL), (3, 9, TALL), (4, 9, TALL)), "videos.pexels.com": clip, "pixabay.com/api": pixabay(
        (7, 9, (1920, 1080)), (8, 9, (1080, 1920))), "cdn.pixabay.com": clip})
    monkeypatch.setattr(stock, "_open", w)
    return w


@needs_ffmpeg
def test_the_first_fitting_clip_is_fetched_once(web, monkeypatch, tmp_path):
    c = web.fetch("ocean waves", 2)
    search, load = web.calls
    assert "orientation=portrait" in search.full_url and "query=ocean+waves" in search.full_url and search.get_header("Authorization") == KEY
    assert load.full_url.endswith("/3/1080.mp4") and load.get_header("Authorization") is None  # 1 is wide, 2 too short; the key stays with the API
    assert c.provider == "pexels" and c.rights["source_url"].endswith("/3/") and c.rights["creator"] == "Maker 3"
    assert c.rights["commercial_use"] == "allowed" and "not cleared" in c.caveat
    monkeypatch.delenv("PEXELS_API_KEY")
    assert web.fetch("Ocean Waves", 2) == c and len(web.calls) == 2  # from the cache, even without a key
    c.source.path.write_bytes(b"damaged")
    assert sha256_file(web.fetch("ocean waves", 2).source.path) and len(web.calls) == 3
    assert web.fetch("ocean waves", 2, used={c.rights["source_url"]}).rights["creator"] == "Maker 4"
    assert KEY not in "".join(f.read_text(encoding="utf-8") for f in (tmp_path / "state/stock").glob("*.json"))


@needs_ffmpeg
def test_pixabay_is_asked_when_pexels_has_nothing(web, monkeypatch):
    monkeypatch.setenv("PIXABAY_API_KEY", KEY)
    web.answers["api.pexels.com"] = pexels()
    c = web.fetch("harbour", 2)
    assert c.provider == "pixabay" and c.rights["source_url"].endswith("id-8/") and c.rights["license_id"] == "Pixabay Content License"
    assert "safesearch=true" in web.calls[1].full_url


@needs_ffmpeg
def test_limits_are_waited_for_and_then_reported(web):
    good = web.answers["api.pexels.com"]
    web.answers["api.pexels.com"] = [error(429, Retry_After="7"), error(503), TimeoutError(), good]
    assert web.fetch("a", 2) and web.slept == [7, 2, 4]
    web.answers["api.pexels.com"] = error(429)
    with pytest.raises(stock.StockError, match="429 after 4 tries"):
        web.fetch("b", 2)
    web.slept.clear()
    web.answers["api.pexels.com"] = error(429, Retry_After="3600")
    with pytest.raises(stock.StockError, match="wait 3600 s"):
        web.fetch("b", 2)
    assert web.slept == []


@pytest.mark.parametrize("answer, word", [(error(401), "check PEXELS_API_KEY"), (error(404), "HTTP 404"), (b"<html>", "unusable answer"), (b'{"videos": [{}]}', "unusable answer"),
                                          (b"[]", "unusable answer"), (pexels((1, 9, [(1920, 1080)])), "no unused portrait clip"),
                                          (pexels((1, 9, [(180, 320)])), "no unused portrait")])
def test_bad_answers_are_explained_without_the_key(web, answer, word):
    web.answers["api.pexels.com"] = answer
    with pytest.raises(stock.StockError, match=word) as e:
        web.fetch("a", 2)
    assert KEY not in str(e.value) and web.slept == []


@needs_ffmpeg
def test_other_hosts_and_broken_files_are_refused(web, tmp_path):
    web.answers["api.pexels.com"] = pexels((3, 9, TALL)).replace(b"https://videos.pexels.com", b"https://evil.example.com")
    with pytest.raises(stock.StockError, match="no unused portrait"):
        web.fetch("a", 2)
    web.answers |= {"api.pexels.com": pexels((3, 9, TALL)), "videos.pexels.com": b"not a film"}
    with pytest.raises(stock.StockError, match="cannot be decoded"):
        web.fetch("b", 2)
    assert not [f for f in (tmp_path / "state/stock").iterdir() if f.suffix != ".json"]


def test_no_key_names_both_variables():
    with pytest.raises(stock.StockError, match="set PEXELS_API_KEY or PIXABAY_API_KEY"):
        stock.fetch("a", 2)


def test_stock_query_in_a_brief():
    shot = {"picture": "p", "cause": "c", "seconds": 1, "stock_query": "sea"}
    assert json.loads(brief(shots=[shot]).model_dump_json())["shots"][0]["stock_query"] == "sea"
    assert "stock_query" not in brief().model_dump_json()  # an older FrameCraft can read a brief that does not use it
    for bad in ({"source": "a.mp4"}, {"engine": "procedural"}):
        with pytest.raises(ValidationError, match="stock_query finds the clip"):
            brief(shots=[{**shot, **bad}])


@needs_ffmpeg
@needs_font
def test_stock_shots_go_through_the_whole_pipeline(web, tmp_path):
    shot = {"picture": "p", "cause": "c", "seconds": 1.5, "stock_query": "sea", "card": "Sea"}
    fx = {"picture": "p", "cause": "c", "seconds": 1, "params": {"effect": "ribbons"}}
    b = brief(shots=[shot, fx])
    r = Autopilot(b, tmp_path / "o").run()
    assert r["status"] == "HOLD", r["stages"][-1]["detail"]
    assert r["stages"][1]["engines"]["shot-02"] == "source" and r["stages"][4]["converted"] == ["shot-02"]
    assert r["stages"][1]["stock"] == {"shot-02": "https://www.pexels.com/video/3/"}
    record = {a["asset_id"]: a for a in json.loads((tmp_path / "o/provenance.json").read_text(encoding="utf-8"))["assets"]}
    a = record["shot-02"]
    assert (a["provider"], a["creator"], a["license_id"], a["commercial_use"], a["origin"]) == ("pexels", "Maker 3", "Pexels License", "allowed", "provided")
    assert a["source_url"] == "https://www.pexels.com/video/3/" and "not cleared" in a["caveat"] and "caveat" not in record["hook-a"] and "shot-02" in record["film-A"]["parents"]
    calls = len(web.calls)
    r = Autopilot(brief(shots=[shot, fx], assets=[{"asset_id": "shot-02", "commercial_use": "forbidden"}]), tmp_path / "o").run()
    assert r["error_code"] == "RIGHTS_BLOCKED" and "shot-02: commercial use forbidden" in r["stages"][-1]["detail"] and len(web.calls) == calls
    a = next(x for x in json.loads((tmp_path / "o/provenance.json").read_text(encoding="utf-8"))["assets"] if x["asset_id"] == "shot-02")
    assert a["creator"] == "Maker 3"  # a declaration adds to what the provider said


def test_a_missing_clip_has_its_own_error_code_and_hooks_share_one(tmp_path, monkeypatch):
    hook = {"picture": "a", "cause": "b", "seconds": 1, "stock_query": "sea"}
    b = brief(hooks=[{**hook, "card": "A"}, {**hook, "card": "B"}], shots=[hook])
    r = Autopilot(b, tmp_path / "o").run()
    assert r["error_code"] == "STOCK_UNAVAILABLE" and r["stages"][-1]["name"] == "routing"
    seen = []

    def fetch(query, seconds, w, h, *, used):
        seen.append(len(used))
        return stock.Clip(source=stock.SourceRef(path=f"{len(seen)}.mp4"), provider="pexels", rights={"source_url": str(len(seen))})

    monkeypatch.setattr(stock, "fetch", fetch)
    pilot = Autopilot(b, tmp_path / "o", ab=True)
    pilot.resolve()
    pilot.find_stock()
    assert seen == [0, 1] and pilot.sources["hook-a"] == pilot.sources["hook-b"] != pilot.sources["shot-02"]
