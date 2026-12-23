"""fal.ai without fal.ai: scripted answers in the form of its published API. Nothing here was run with a real account."""
import io
import json
import urllib.error
from email.message import Message

import pytest
from conftest import moving, needs_ffmpeg
from test_autopilot import brief

from framecraft import cli, doctor
from framecraft.backends import fal_video
from framecraft.backends.base import BackendError, JobSpec
from framecraft.backends.fal_video import FalVideoBackend, Ledger
from framecraft.backends.registry import BACKENDS, backend, ready
from framecraft.media import probe
from framecraft.pipeline import autopilot
from framecraft.pipeline.autopilot import Autopilot

MODEL = "fal-ai/wan-25-preview/text-to-video"
Q = "https://queue.fal.run/fal-ai/wan-25-preview/requests/r-1"
KEY = "id-1:s3cret"
EXACT = {"currency": "USD", "status": "complete", "confidence": "exact", "cost_total": "0.250000000", "items": [{"error": None}]}
SENT = {"request_id": "r-1", "status_url": f"{Q}/status", "response_url": Q}
CLIP = "https://v3.fal.media/files/x/clip.mp4"


class Fal:
    """Each kind of request has a list of answers; the last one repeats. An exception is raised, bytes are a file."""

    def __init__(self, clip: bytes):
        self.calls = []
        self.price, self.post, self.status, self.result, self.file = [EXACT], [SENT], [{"status": "IN_QUEUE"}, {"status": "COMPLETED"}], [{"video": {"url": CLIP}}], [clip]
        self.on_post = lambda: None

    def open(self, req, timeout):
        assert timeout
        url, kind = req.full_url, None
        host = url.split("/")[2]
        if host == "api.fal.ai":
            kind = "price"
        elif host == "queue.fal.run":
            kind = "post" if req.get_method() == "POST" else "status" if url.endswith("/status") else "result"
        else:
            kind = "file"
        self.calls.append((kind, req))
        if kind == "post":
            self.on_post()
        answers = getattr(self, kind)
        got = answers.pop(0) if len(answers) > 1 else answers[0]
        if isinstance(got, Exception):
            raise got
        r = io.BytesIO(got if isinstance(got, bytes) else json.dumps(got).encode())
        r.headers = Message()
        if isinstance(got, bytes):
            r.headers["Content-Length"] = str(len(got))
        return r

    def count(self, kind):
        return sum(k == kind for k, _ in self.calls)


def http(code, body=b"{}"):
    return urllib.error.HTTPError("https://x", code, "x", Message(), io.BytesIO(body))


def job(id="shot-02", **kw):
    params = {"model": MODEL, "input": {"duration": "5", "aspect_ratio": "9:16"}} | kw.pop("params", {})
    return JobSpec(**{"id": id, "project": "film", "kind": "video", "prompt": "Waves break", "num_frames": 48, "fps": 24, "params": params} | kw)


@pytest.fixture(scope="module")
def clip(make_video):
    return make_video(moving(125, 90, 160)).read_bytes()


@pytest.fixture
def fal(clip, monkeypatch):
    f = Fal(clip)
    monkeypatch.setattr(fal_video, "_open", f.open)
    monkeypatch.setenv("FAL_KEY", KEY)
    return f


@pytest.fixture
def make(tmp_path):
    return lambda **kw: FalVideoBackend(tmp_path / "clips", sleep=lambda s: None, **{"max_usd": 1, **kw})


def rows():
    return json.loads(Ledger().path.read_text(encoding="utf-8"))["requests"]


# ---------- offline ----------
@pytest.mark.parametrize("change, word", [
    ({"params": {"model": "fal-ai/wan/image-to-video"}}, "text-to-video endpoint"), ({"params": {"model": "../text-to-video"}}, "text-to-video endpoint"),
    ({"params": {"model": "https://evil.example/a/text-to-video"}}, "text-to-video endpoint"), ({"params": {"model": None}}, "text-to-video endpoint"),
    ({"params": {"input": {"duration": "5", "image_url": "x"}}}, "names files"), ({"params": {"input": {"duration": 5, "ref": ["https://a/b.png"]}}}, "names files"),
    ({"params": {"input": {"duration": 5, "ref": "data:image/png;base64,"}}}, "names files"), ({"params": {"input": {}}}, "length of the clip"),
    ({"params": {"input": {"duration": "1"}}}, "shot needs 2.00 s"), ({"params": {"input": {"duration": "5", "prompt": "x"}}}, "come from the shot"),
    ({"params": {"typo": 1}}, "unknown params"), ({"prompt": " "}, "prompt is empty"), ({"kind": "image"}, "cannot render kind image")])
def test_only_text_becomes_video(make, change, word):
    assert word in "; ".join(make().validate(job(**change)))
    assert make().validate(job()) == [] == make().validate(job(params={"input": {}, "seconds": 4}))


def test_keyframes_are_refused(make, frame_files):
    from framecraft.backends.base import StartEndFrameSpec
    assert "from text only" in "; ".join(make().validate(job(frames=StartEndFrameSpec.lock(frame_files[0]))))


def test_plan_is_offline_and_auto_never_chooses_it(make, monkeypatch):
    r = make().plan(job()).metadata
    assert r["request"] == {"endpoint_id": MODEL, "input": {"duration": "5", "aspect_ratio": "9:16", "prompt": "Waves break"}}
    assert r["spent_usd"] == "0" and r["sent_before"] is None
    assert "fal_video" not in autopilot.ENGINES["video"] and not BACKENDS["fal_video"].free and ready("fal_video") is False
    assert {x["check"]: x["detail"] for x in doctor.keys()}["engine fal_video"].startswith("FAL_KEY not set")
    monkeypatch.setenv("FAL_KEY", KEY)
    row = {x["check"]: x for x in doctor.keys()}["engine fal_video"]
    assert ready("fal_video") is True and row["status"] == "ok" and "s3cret" not in str(row)


# ---------- sending once ----------
@needs_ffmpeg
def test_the_intent_is_on_disk_before_the_request_and_the_clip_is_paid_for_once(fal, make, tmp_path):
    seen = []
    fal.on_post = lambda: seen.extend(rows())
    r = make().submit(job())
    assert r.status == "succeeded" and probe(r.outputs[0])["frames"] == 125 and r.metadata == {"request_id": "r-1", "model": MODEL, "usd": "0.250000000", "usd_source": "estimate"}
    assert len(seen) == 1 and (seen[0]["status"], seen[0]["model"], seen[0]["usd"]) == ("submitting", MODEL, "0.250000000") and len(seen[0]["key"]) == 64 and seen[0]["time"] > 0
    post = next(q for k, q in fal.calls if k == "post")
    assert post.full_url == f"https://queue.fal.run/{MODEL}" and post.get_header("X-fal-no-retry") == "1" and post.get_header("Authorization") == f"Key {KEY}"
    assert json.loads(post.data) == {"duration": "5", "aspect_ratio": "9:16", "prompt": "Waves break"}
    file = next(q for k, q in fal.calls if k == "file")
    assert file.full_url == CLIP and "Authorization" not in file.headers and KEY not in str(file.headers)
    assert KEY not in Ledger().path.read_text(encoding="utf-8") and rows()[0]["status"] == "succeeded"
    n = len(fal.calls)
    assert make().submit(job()).status == "succeeded" and len(fal.calls) == n  # not even a question
    r.outputs[0].unlink()  # lost: fetched again, not paid again
    make().submit(job())
    assert fal.count("post") == 1 and r.outputs[0].is_file()
    make().submit(job(seed=9))  # the shot moved to another place in the brief; fal.ai would get the same request
    assert fal.count("post") == 1


@pytest.mark.parametrize("answer", [TimeoutError("slow"), ConnectionResetError("gone"), http(500), http(503), http(302), http(408), b"no json", b"[1]"])
def test_no_clear_answer_stops_until_somebody_forces_it(fal, make, answer):
    fal.post = [answer]
    with pytest.raises(BackendError, match="not sent again"):
        make().submit(job())
    assert rows()[0]["status"] == "submitting"
    fal.post = [SENT]
    for call in (make().submit, make().resume):
        with pytest.raises(BackendError, match="--force-resend shot-02"):
            call(job())
    assert fal.count("post") == 1
    with pytest.raises(BackendError, match="--force-resend"):  # another shot's name does not open it
        make(force_resend=("shot-03",)).submit(job())


@needs_ffmpeg
def test_a_forced_request_is_sent_and_counted_again(fal, make):
    fal.post = [TimeoutError(), SENT]
    with pytest.raises(BackendError):
        make().submit(job())
    with pytest.raises(BackendError, match="brings film to 0.5"):  # the lost one counts
        make(max_usd="0.4", force_resend=("shot-02",)).submit(job())
    make(max_usd="0.5", force_resend=("shot-02",)).submit(job())
    assert [r["status"] for r in rows()] == ["submitting", "succeeded"] and fal.count("post") == 2


def test_a_crash_during_the_request_counts_as_sent(fal, make):
    def crash():
        raise KeyboardInterrupt
    fal.on_post = crash
    with pytest.raises(KeyboardInterrupt):
        make().submit(job())
    fal.on_post = lambda: None
    with pytest.raises(BackendError, match="no answer is on record"):
        make().submit(job())
    assert fal.count("post") == 1


@needs_ffmpeg
def test_a_clear_refusal_costs_nothing(fal, make):
    fal.post = [http(422, b'{"detail": "bad duration for id-1:s3cret"}'), SENT]
    with pytest.raises(BackendError, match="refused shot-02: HTTP 422") as e:
        make().submit(job())
    assert "s3cret" not in str(e.value) and rows()[0]["status"] == "rejected"
    assert make(max_usd="0.25").submit(job()).status == "succeeded"


# ---------- waiting and fetching ----------
@needs_ffmpeg
def test_a_run_that_gave_up_waiting_goes_on_later(fal, make):
    fal.status = [{"status": "IN_PROGRESS"}]
    ticks = iter(range(0, 10**6, 1000))
    with pytest.raises(BackendError, match="request r-1 is paid for and kept"):
        make(clock=lambda: next(ticks)).submit(job())
    assert rows()[0]["status"] == "submitted"
    fal.status = [TimeoutError(), http(503), {"status": "COMPLETED"}]
    assert make(max_usd=0).submit(job()).status == "succeeded" and fal.count("post") == 1 and fal.count("price") == 1  # no budget is needed to fetch


def test_completed_can_mean_failed(fal, make):
    fal.status = [{"status": "COMPLETED", "error": "Runner died", "error_type": "runner_disconnected"}]
    with pytest.raises(BackendError, match="r-1: runner_disconnected Runner died"):
        make().submit(job())
    assert rows()[0]["status"] == "failed" and fal.count("result") == 0
    with pytest.raises(BackendError, match="--force-resend"):
        make().submit(job())
    assert fal.count("post") == 1


@pytest.mark.parametrize("url", ["http://queue.fal.run/x", "https://queue.fal.run.evil.example/x", "https://queue.fal.run:@evil.example/x", "https://queue.fal.run:444/x",
                                 "https://evil.example/queue.fal.run", "https://rest.fal.ai/x", ""])
@pytest.mark.parametrize("field", ["status_url", "response_url"])
def test_the_key_goes_to_the_queue_only(fal, make, url, field):
    fal.post = [{**SENT, field: url}]
    with pytest.raises(BackendError, match="without usable addresses, request r-1"):
        make().submit(job())
    assert fal.count("post") == 1 == len(fal.calls) - 1 and rows()[0]["request_id"] == "r-1"
    if url:
        with pytest.raises(BackendError, match="another host"):
            make()._ask("GET", url)


@pytest.mark.parametrize("url", ["https://evil.example/a.mp4", "http://v3.fal.media/a.mp4", "https://fal.media.evil.example/a.mp4", "https://evilfal.media/a.mp4",
                                 "https://u:@fal.media/a.mp4", "https://fal.media:8443/a.mp4", "https://127.0.0.1/a.mp4", "file:///etc/passwd"])
def test_clips_come_from_fal_media_only(fal, make, url, tmp_path):
    fal.result = [{"video": {"url": url}}]
    for _ in range(2):
        with pytest.raises(BackendError, match="request r-1 lies on a host that is not fal.media"):
            make().submit(job())
    assert fal.count("file") == 0 and fal.count("post") == 1 and rows()[0]["request_id"] == "r-1" and not list(tmp_path.rglob("*.mp4*"))


@needs_ffmpeg
@pytest.mark.parametrize("file, word", [(http(302), "HTTP 302"), (b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n", "no video"),
                                        (b"\0\0\0\x18ftypmp42" + b"\0" * 64, "cannot be decoded"),
                                        (ConnectionResetError(), "ConnectionResetError"), (b"x" * 5000, "larger than")])
def test_a_bad_download_is_thrown_away_and_can_be_repeated(fal, make, file, word, tmp_path, monkeypatch):
    good, fal.file = fal.file, [file]
    if word == "larger than":
        monkeypatch.setattr(fal_video, "MAX_BYTES", 4000)
    with pytest.raises(BackendError, match=word):
        make().submit(job())
    assert not list(tmp_path.rglob("*.mp4*")) and rows()[0]["status"] == "submitted"
    monkeypatch.setattr(fal_video, "MAX_BYTES", 10**9)
    fal.file = good
    assert make().submit(job()).status == "succeeded" and fal.count("post") == 1


def test_redirects_are_refused_by_the_opener():
    from framecraft.backends.comfy_remote import _NoRedirect
    assert _NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.example") is None


# ---------- money ----------
@pytest.mark.parametrize("price, word", [
    ({**EXACT, "status": "partial"}, "status partial"), ({**EXACT, "confidence": "approximate"}, "confidence approximate"), ({**EXACT, "cost_total": None}, "no exact price"),
    ({**EXACT, "currency": "EUR"}, "no exact price"), ({**EXACT, "cost_total": "NaN"}, "no exact price"), ({**EXACT, "cost_total": "-1"}, "no exact price"),
    ({"status": "complete", "confidence": "unavailable", "items": [{"error": {"type": "not_supported"}}]}, "not_supported"), (http(500), "HTTP 500"), (http(302), "HTTP 302"),
    (TimeoutError("slow"), "TimeoutError"), (b"<html>", "no exact price")])
def test_only_an_exact_price_is_enough(fal, make, price, word):
    fal.price = [price]
    with pytest.raises(BackendError, match=word) as e:
        make().submit(job())
    assert "--accept-usd" in str(e.value) and fal.count("post") == 0 and not Ledger().path.exists()


@needs_ffmpeg
def test_a_person_can_state_the_price(fal, make):
    fal.price = [{**EXACT, "confidence": "approximate", "cost_total": "0.60"}]
    with pytest.raises(BackendError, match="more than --accept-usd 0.5"):
        make(accept_usd="0.5").submit(job())
    with pytest.raises(BackendError, match="--max-usd is 0.65"):  # the stated price counts, not the quote
        make(accept_usd="0.7", max_usd="0.65").submit(job())
    assert fal.count("post") == 0
    r = make(accept_usd="0.7").submit(job())
    assert (r.metadata["usd"], r.metadata["usd_source"]) == ("0.7", "accepted by you")


def test_the_request_for_a_price_is_the_request_that_is_sent(fal, make):
    fal.post = [http(400)]
    with pytest.raises(BackendError):
        make().submit(job())
    ask, post = fal.calls[0][1], fal.calls[1][1]
    assert ask.full_url == "https://api.fal.ai/v1/models/pricing/estimate?expand=account_pricing"
    assert json.loads(ask.data) == {"items": [{"endpoint_id": MODEL, "input": json.loads(post.data)}]}


@needs_ffmpeg
def test_the_budget_adds_up_over_runs_and_folders(fal, make, tmp_path):
    with pytest.raises(BackendError, match="give a budget"):
        make(max_usd=0).submit(job())
    assert fal.calls == []
    make(max_usd="0.5").submit(job("a"))
    FalVideoBackend(tmp_path / "elsewhere", max_usd="0.5", sleep=lambda s: None).submit(job("b"))
    with pytest.raises(BackendError, match="c costs 0.250000000 USD, which brings film to 0.750000000 USD; --max-usd is 0.5"):
        make(max_usd="0.5").submit(job("c"))
    assert fal.count("post") == 2 and len(rows()) == 2
    make(max_usd="0.25").submit(job("c", project="another"))
    assert make().plan(job("d")).metadata["spent_usd"] == "0.500000000"


def test_a_damaged_ledger_is_not_an_empty_one(fal, make):
    Ledger().path.parent.mkdir(parents=True, exist_ok=True)
    Ledger().path.write_text("{", encoding="utf-8")
    with pytest.raises(BackendError, match="damaged"):
        make().submit(job())
    assert fal.calls == []


def test_without_a_key_nothing_happens(make):
    with pytest.raises(BackendError, match="set FAL_KEY"):
        make().submit(job())


# ---------- pipeline ----------
@needs_ffmpeg
def test_autopilot_asks_the_ledger_first(fal, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fal_video.time, "sleep", lambda s: None)
    shot = {"picture": "Waves break", "cause": "Wind", "seconds": 1, "kind": "video", "engine": "fal_video", "params": {"model": MODEL, "input": {"duration": "5"}}}
    b = brief(shots=[shot, {"picture": "p", "cause": "c", "seconds": 1, "params": {"effect": "ribbons"}}])

    def render(b, folder="o", submit=True, **paid):
        pilot = Autopilot(b, tmp_path / folder, submit=submit, paid=paid)
        pilot.out.mkdir(exist_ok=True)
        for stage in (pilot.resolve, pilot.route, pilot.storyboard, pilot.plan):
            stage()
        return pilot, pilot.render()

    assert "--submit" in render(b, submit=False)[1]["waiting"]["shot-02"] and "--max-usd" in render(b)[1]["waiting"]["shot-02"] and fal.calls == []
    fal.post = [ConnectionResetError()]
    assert "not sent again" in render(b, max_usd=1)[1]["waiting"]["shot-02"]
    fal.post = [SENT]
    monkeypatch.setattr(FalVideoBackend, "submit", lambda self, job, real=FalVideoBackend.submit: sent.append(job.id) or real(self, job))
    sent = []
    assert "--force-resend shot-02" in render(b, max_usd=1)[1]["waiting"]["shot-02"] and sent == []  # submit() was not even called
    pilot, r = render(b, max_usd=1, force_resend=("shot-02",))
    assert r["status"] == "PASS" and sent == ["shot-02"] and fal.count("post") == 2 and r["converted"] == ["shot-02"]
    assert render(b, max_usd=1)[1]["rendered"] == []
    _, r = render(b, "another folder", max_usd=1)
    assert "shot-02" in r["rendered"] and sent == ["shot-02"] and fal.count("post") == 2  # fetched, not bought
    assert pilot.jobs["shot-02"].params["model"] == MODEL and backend("fal_video", tmp_path).rights(pilot.jobs["shot-02"]) == {"model": MODEL, "commercial_use": "unknown"}
    with pytest.raises(ValueError, match="unknown shots"):
        Autopilot(b, tmp_path / "o", paid={"force_resend": ("typo",)})
    for bad in ("-1", "nan", "inf", "x"):
        with pytest.raises(SystemExit):
            cli.main(["autopilot", "b.json", "--max-usd", bad])


@needs_ffmpeg
def test_command_line(fal, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(fal_video.time, "sleep", lambda s: None)
    (tmp_path / "j.json").write_text(job().model_dump_json(), encoding="utf-8")
    args = ["submit", "fal_video", str(tmp_path / "j.json"), "--out", str(tmp_path)]
    assert cli.main(args) == 1 and "--max-usd" in capsys.readouterr().err
    assert cli.main([*args, "--max-usd", "0.3"]) == 0 and json.loads(capsys.readouterr().out)["metadata"]["request_id"] == "r-1"
