"""What an independent audit of v1.5.0 found. The tests state what the documents promise; three guard what was right before and has to stay so."""
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from conftest import needs_ffmpeg
from test_fal import EXACT, SENT, clip, fal, http, job, make, rows  # noqa: F401
from test_hardware import FakeFfmpeg, timeline  # noqa: F401
from test_studio import alive, ask, root, sha, wait, web  # noqa: F401

from framecraft import cli, hardware, media
from framecraft.backends.base import BackendError
from framecraft.pipeline.autopilot import DEMO
from framecraft.post import master_assembler
from framecraft.post.master_assembler import assemble

# ruff: noqa: F811


# ---------- fal.ai: paid once ----------
@needs_ffmpeg
@pytest.mark.parametrize("change", [{}, {"seed": 9}])  # the same shot, and the same request from another place of the brief
def test_a_refused_resend_does_not_hide_the_paid_clip(make, fal, change):
    make().submit(job())
    fal.post = [http(429)]
    with pytest.raises(BackendError):
        make(force_resend=["shot-02"]).submit(job())
    fal.post = [SENT]
    assert make().submit(job(**change)).status == "succeeded" and fal.count("post") == 2  # the paid one and the refused one
    assert [r["status"] for r in rows()] == ["succeeded", "rejected"] and make().plan(job(**change)).metadata["sent_before"]["status"] == "succeeded"


@needs_ffmpeg
def test_two_runs_with_the_same_request_and_other_keys_pay_once(make, fal):
    late = make()

    def price(request, real=late.price):  # the other run sends while this one asks for the price
        make().submit(job(seed=9))
        return real(request)

    late.price = price
    with pytest.raises(BackendError, match="just sent by another run"):
        late.submit(job())
    assert fal.count("post") == 1 and make().submit(job()).status == "succeeded" and fal.count("post") == 1


@needs_ffmpeg
@pytest.mark.parametrize("code", [400, 404, 422])
def test_an_error_of_the_file_host_does_not_fail_a_paid_clip(make, fal, code):
    good, fal.file = fal.file, [http(code)]
    with pytest.raises(BackendError, match=f"HTTP {code}.*paid for and kept"):
        make().submit(job())
    assert rows()[-1]["status"] == "submitted"
    fal.file = good
    assert make().submit(job()).status == "succeeded" and fal.count("post") == 1


def test_a_refusal_of_the_model_is_still_a_failure(make, fal):
    fal.result = [http(422)]
    with pytest.raises(BackendError, match="failed at fal.ai"):
        make().submit(job())
    assert rows()[-1]["status"] == "failed"


def test_an_accepted_price_is_more_than_zero(make, fal):
    fal.price = [EXACT | {"cost_total": None}]
    for zero in (0, "0", "0.00"):
        with pytest.raises(ValueError, match="more than 0"):
            make(max_usd="0.01", accept_usd=zero)
        with pytest.raises(SystemExit):
            cli.main(["autopilot", "b.json", "--max-usd", "1", "--accept-usd", str(zero)])
    assert fal.calls == []


def test_two_lengths_that_differ_are_refused_before_sending(make, fal):
    bad = job(params={"seconds": 10, "input": {"duration": "5"}})
    assert "params.seconds says 10 and params.input.duration 5" in "; ".join(make().validate(bad))
    with pytest.raises(BackendError):
        make().submit(bad)
    assert fal.calls == [] and make().validate(job(params={"seconds": 5, "input": {"duration": "5s"}})) == []


def test_the_ledger_is_flushed_to_the_disk_before_the_request(make, fal, monkeypatch):
    done = []
    monkeypatch.setattr(media.os, "fsync", lambda fd, real=os.fsync: done.append("disk") or real(fd))
    fal.on_post = lambda: done.append("request")
    fal.post = [http(422)]
    with pytest.raises(BackendError):
        make().submit(job())
    assert "disk" in done[:done.index("request")]


def test_files_in_the_making_have_names_of_their_own(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(media.os, "replace", lambda a, b, real=os.replace: seen.append(Path(a).name) or real(a, b))
    for text in "ab":
        media.atomic_write_text(tmp_path / "x.json", text)
    assert len(set(seen)) == 2 and [p.name for p in tmp_path.glob("x*")] == ["x.json"] and (tmp_path / "x.json").read_text() == "b"


# ---------- hardware encoders: back to libx264 ----------
class Broken(FakeFfmpeg):
    mode = ""

    def popen(self, cmd, *a, **k):
        def python(code, *args):
            return self.real([sys.executable, "-c", code, *args], *a, **k)

        cmd = list(cmd)
        if "-c:v" in cmd and cmd[cmd.index("-c:v") + 1].startswith("h264_"):
            bars = cmd[-1].endswith("bars.mp4")
            if self.mode == "garbage" and not bars:
                return python("import sys; sys.stdin.buffer.read(); open(sys.argv[1], 'wb').write(b'x' * 5000)", cmd[-1])
            if self.mode == "hang" and bars:
                return python("import time; time.sleep(600)")
            if self.mode == "starter" and bars:  # ffmpeg behind a small starter, as some package managers install it
                return python("import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(600)'])")
        if self.mode == "list" and "-encoders" in cmd or self.mode == "version" and "-version" in cmd:
            return python("raise SystemExit(1)")
        if self.mode == "slow list" and "-encoders" in cmd:
            raise subprocess.TimeoutExpired("ffmpeg", 30)
        return super().popen(cmd, *a, **k)


@pytest.fixture
def broken(monkeypatch):
    return Broken(monkeypatch)


@needs_ffmpeg
@pytest.mark.parametrize("mode, word", [
    ("garbage", "cannot be read"), ("list", "could not be listed"), ("slow list", "could not be listed"), ("version", "could not be identified")])
def test_a_broken_encoder_never_stops_the_film(broken, timeline, tmp_path, mode, word):
    broken.mode = mode
    r = assemble(timeline, tmp_path / "m.mp4", encoder="auto")
    assert r["encoder_used"] == "libx264" and word in r["fallback_reason"] and media.probe(tmp_path / "m.mp4")["frames"] == 12
    assert [p.name for p in tmp_path.glob("m*")] == ["m.mp4"]


@needs_ffmpeg
def test_an_error_of_the_driver_query_or_a_damaged_store_never_stops_the_film(broken, timeline, tmp_path, monkeypatch):
    hardware._store().parent.mkdir(parents=True, exist_ok=True)
    hardware._store().write_text('{"no list": 1}', encoding="utf-8")
    broken.bad = "film:dies"
    assert assemble(timeline, tmp_path / "m.mp4", encoder="auto")["encoder_used"] == "libx264"
    monkeypatch.setattr(hardware, "driver", lambda: 1 / 0)
    assert "division" in assemble(timeline, tmp_path / "m.mp4", encoder="auto")["fallback_reason"]


@needs_ffmpeg
@pytest.mark.parametrize("mode", ["hang", "starter"])
def test_a_test_that_hangs_is_ended(broken, monkeypatch, mode):
    monkeypatch.setattr(hardware, "TEST_S", 3)
    broken.mode, started, real = mode, [], broken.real
    broken.real = lambda *a, **k: started.append(real(*a, **k)) or started[-1]
    at = time.monotonic()
    codec, why = hardware.choose("auto", 1080, 1920)
    assert codec.name == "libx264" and "no result within 3 s" in why and time.monotonic() - at < 120  # the stand-in sleeps for 600 s
    assert all(p.wait(60) is not None for p in started)


@needs_ffmpeg
def test_a_program_that_cannot_be_ended_does_not_hold_up_the_film(broken, monkeypatch):
    monkeypatch.setattr(hardware, "TEST_S", 0.5)
    monkeypatch.setattr(hardware, "GRACE_S", 0.5)
    let_go = threading.Event()
    monkeypatch.setattr(media, "kill_tree", lambda p, real=media.kill_tree: (let_go.wait(120), real(p)))
    broken.mode = "hang"
    try:
        assert hardware.choose("auto", 320, 576)[0].name == "libx264" and not let_go.is_set()
        assert [t for t in threading.enumerate() if t.name == "encoder test"]  # it is still stuck, and nobody waits for it
    finally:
        let_go.set()
        for t in threading.enumerate():
            if t.name == "encoder test":
                t.join(60)


@needs_ffmpeg
def test_a_source_that_cannot_be_decoded_is_still_the_error_it_is(broken, timeline, tmp_path, monkeypatch):
    made = []
    monkeypatch.setattr(master_assembler, "_write", lambda *a, real=master_assembler._write: made.append(1) or real(*a))
    source = Path(timeline.cuts[0].source)
    good = source.read_bytes()
    try:
        source.write_bytes(good[:len(good) // 2])
        monkeypatch.setattr(type(timeline), "source_errors", lambda self: [])
        with pytest.raises(RuntimeError) as e:
            assemble(timeline, tmp_path / "m.mp4", encoder="auto")
    finally:
        source.write_bytes(good)
    assert not isinstance(e.value, media.EncodeError) and made == [1]


@needs_ffmpeg
def test_two_films_in_one_folder_do_not_share_the_unfinished_file(timeline, tmp_path, monkeypatch):
    parts, old, new = [], tmp_path / "m.0123abcd.part.mp4", tmp_path / "m.4567abcd.part.mp4"
    monkeypatch.setattr(master_assembler, "Encoder", lambda out, *a, real=master_assembler.Encoder, **k: parts.append(out) or real(out, *a, **k))
    for p in (old, new):
        p.write_bytes(b"x")
    os.utime(old, (time.time() - 90000,) * 2)
    for _ in range(2):
        assemble(timeline, tmp_path / "m.mp4")
    assert len(set(parts)) == 2 and not old.exists() and new.exists()  # what a killed run left behind goes, what another one may be writing stays


# ---------- Studio ----------
def test_a_brief_that_changed_takes_the_command_for_publishing_away(web, root):
    p = root / "影片"
    (p / "report.json").write_text(json.dumps({"status": "HOLD", "brief_sha256": sha(p), "variants": "A", "stages": []}), encoding="utf-8")
    page = "/api/project?name=%E5%BD%B1%E7%89%87"
    r = ask(web, "GET", page)[1]
    assert r["publish"] and r["stale"] is False
    d = json.loads(r["brief"])
    d["meta"]["title"] = "Something nobody has watched"
    assert ask(web, "POST", "/api/save", {"project": "影片", "text": json.dumps(d), "sha256": r["sha256"]})[0] == 200
    r = ask(web, "GET", page)[1]
    assert r["publish"] is None and r["stale"] is True
    (p / "brief.json").write_bytes(DEMO.read_bytes())
    assert ask(web, "GET", page)[1]["publish"]
    (p / "report.json").write_text(json.dumps({"status": "HOLD", "variants": "A", "stages": []}), encoding="utf-8")  # of an older version
    r = ask(web, "GET", page)[1]
    assert r["publish"] is None and r["stale"] is True


@pytest.mark.parametrize("head", ["Content-Length: {n}", "Transfer-Encoding: chunked"])
def test_the_body_of_a_refused_host_is_not_the_next_request(web, head):
    inner = f"GET /api/projects HTTP/1.1\r\nHost: {web.address}\r\nX-FrameCraft-Token: {web.studio.token}\r\n\r\n".encode()
    got = b""
    with socket.create_connection(web.server_address, timeout=10) as c:
        c.sendall(f"POST /api/run HTTP/1.1\r\nHost: evil.example\r\n{head.format(n=len(inner))}\r\n\r\n".encode() + inner)
        try:
            while data := c.recv(65536):  # ends, because the server closes the line
                got += data
        except ConnectionResetError:
            pass
    assert got.count(b"HTTP/1.1 ") <= 1 and b"projects" not in got
    if "Length" in head:
        assert got.startswith(b"HTTP/1.1 403") and b"Connection: close" in got


def test_cancel_reaches_what_the_run_left_behind(web):
    run = web.studio.runner
    child = "import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)']).pid, flush=True)"
    run.add("a", "film", [sys.executable, "-c", child])  # ends at once, but its child holds the output open
    end = time.monotonic() + 30
    while (not run.rows()[0]["log"] or run.jobs[0].process.poll() is None) and time.monotonic() < end:
        time.sleep(0.05)
    pid = int(run.rows()[0]["log"][0])
    assert run.rows()[0]["state"] == "running" and alive(pid)
    run.add("b", "film", [sys.executable, "-c", "print('b')"])
    run.cancel(1)
    assert wait(web, 2, "done", seconds=20)["log"] == ["b"] and run.rows()[0]["state"] == "cancelled"
    end = time.monotonic() + 5
    while alive(pid) and time.monotonic() < end:
        time.sleep(0.1)
    assert not alive(pid)
