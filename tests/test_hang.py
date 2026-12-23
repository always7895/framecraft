"""FFmpeg that hangs: one line, exit code 1, and nothing left behind. The stand-in is a starter with the program that hangs below it."""
import json
import os
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from test_studio import alive

from framecraft import cli, media, processes
from framecraft.backends import threejs_fx
from framecraft.media import EncodeError, Encoder, decode, run, tool
from framecraft.post import grade

SLEEP = "import sys, time; open(sys.argv[1], 'a').write(f'{__import__(\"os\").getpid()}\\n'); {before}time.sleep(300)"


class Hang:
    """which: decides by the command whether this one hangs. before: what the inner program does first."""

    def __init__(self, monkeypatch, folder):
        self.pids, self.real, self.which, self.before = folder / "pids.txt", subprocess.Popen, lambda cmd: False, ""
        monkeypatch.setattr(subprocess, "Popen", self.popen)

    def popen(self, cmd, *a, **k):
        if cmd[0] == "ps" or not self.which(list(cmd)):
            return self.real(cmd, *a, **k)
        inner = [sys.executable, "-c", SLEEP.replace("{before}", self.before), str(self.pids), *cmd]
        outer = "import os, subprocess, sys; open(sys.argv[1], 'a').write(f'{os.getpid()}\\n'); sys.exit(subprocess.run(sys.argv[2:]).returncode)"
        want, end = len(self.started()) + 2, time.monotonic() + 120
        p = self.real([sys.executable, "-c", outer, str(self.pids), *inner], *a, **k)
        while len(self.started()) < want and time.monotonic() < end:  # on a busy machine the stand-in starts slower than the limits are long
            time.sleep(0.05)
        p.hangs, wait = True, p.communicate
        p.communicate = lambda *a, timeout=None, **k: wait(*a, timeout=min(timeout or 4, 4), **k)
        return p

    def started(self):
        return [int(x) for x in self.pids.read_text().split()] if self.pids.exists() else []

    def nothing_lives(self):
        pids, end = self.started(), time.monotonic() + 60
        while (left := living(pids)) and time.monotonic() < end:
            time.sleep(0.1)
        return len(pids) >= 2 and not left


def living(pids):
    if os.name != "nt":
        return [p for p in pids if alive(p)]
    import ctypes  # tasklist can take minutes on a busy machine
    kernel, left = ctypes.WinDLL("kernel32"), []
    kernel.OpenProcess.restype = ctypes.c_void_p
    for pid in pids:
        if h := kernel.OpenProcess(0x100000, False, pid):  # SYNCHRONIZE
            if kernel.WaitForSingleObject(ctypes.c_void_p(h), 0) == 0x102:  # not signalled: still running
                left.append(pid)
            kernel.CloseHandle(ctypes.c_void_p(h))
    return left


@pytest.fixture
def hang(monkeypatch, tmp_path):
    monkeypatch.setenv("FRAMECRAFT_STALL_S", "3")
    h = Hang(monkeypatch, tmp_path)
    # only for what hangs: on a busy machine a healthy ffmpeg can need longer than these few seconds
    monkeypatch.setattr(media._Limit, "within", lambda self, seconds, real=media._Limit.within: real(self, seconds if hasattr(self._p, "hangs") else 300))
    yield h
    for pid in living(h.started()):  # only after a failed test
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def encoding(cmd):
    return cmd[-1].endswith(".mp4") and "-i" in cmd and "libx264" in cmd


def one_line(capsys):
    err = capsys.readouterr().err
    return err.startswith("error: ") and err.count("\n") == 1 and err.endswith("\n") and "Traceback" not in err and err


FRAME = np.zeros((320, 180, 3), np.uint8).tobytes()


# ---------- the three pipes and the command ----------
@needs_ffmpeg
def test_a_command_that_hangs(hang, tmp_path, monkeypatch):
    hang.which, out = (lambda cmd: True), tmp_path / "x.mp4"
    hang.before = "open(sys.argv[-1], 'wb').write(b'half'); "
    at = time.monotonic()
    monkeypatch.setenv("FRAMECRAFT_TIMEOUT_S", "4")
    with pytest.raises(RuntimeError, match=r"no result after 4 s$"):
        run([tool("ffmpeg"), "-i", "a", str(out)], out=out)
    assert time.monotonic() - at < 120 and hang.nothing_lives() and not out.exists()


@needs_ffmpeg
def test_a_command_that_is_interrupted_takes_its_children_along(hang, monkeypatch):
    hang.which = lambda cmd: True

    def interrupted(self, *a, real=hang.real.communicate, **k):
        if k.get("timeout") == 4:
            raise KeyboardInterrupt
        return real(self, *a, **k)

    monkeypatch.setattr(hang.real, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run([tool("ffmpeg"), "-version"])
    assert hang.nothing_lives()


@needs_ffmpeg
def test_an_encoder_that_takes_no_more_frames(hang, tmp_path):
    hang.which = encoding
    at = time.monotonic()
    with pytest.raises(EncodeError, match="did not go on for 3 s"), Encoder(tmp_path / "f.mp4", 180, 320, 24) as e:
        for _ in range(500):  # more than any pipe holds
            e.write(FRAME)
    assert time.monotonic() - at < 120 and hang.nothing_lives() and not list(tmp_path.glob("f.mp4*"))


@needs_ffmpeg
def test_an_encoder_that_does_not_finish_its_file(hang, tmp_path, monkeypatch):
    monkeypatch.setenv("FRAMECRAFT_TIMEOUT_S", "4")
    hang.which, hang.before = encoding, "sys.stdin.buffer.read(); open(sys.argv[-1], 'wb').write(b'half'); "
    at = time.monotonic()
    with pytest.raises(EncodeError, match="did not go on for 4 s"), Encoder(tmp_path / "f.mp4", 180, 320, 24) as e:
        for _ in range(5):
            e.write(FRAME)
    assert time.monotonic() - at < 120 and hang.nothing_lives() and not list(tmp_path.glob("f.mp4*"))


@needs_ffmpeg
def test_what_the_encoder_said_is_the_reason_and_not_the_limit(hang, tmp_path):
    hang.which, hang.before = encoding, "sys.stderr.write('No capable\\ndevices'); sys.stderr.flush(); "
    with pytest.raises(EncodeError, match=r"No capable devices \(it did not go on for 3 s\)$") as e, Encoder(tmp_path / "f.mp4", 180, 320, 24) as enc:
        for _ in range(500):
            enc.write(FRAME)
    assert e.value.__cause__ is None


@needs_ffmpeg
def test_an_error_of_the_caller_does_not_wait_for_an_encoder_that_hangs(hang, tmp_path):
    hang.which, at = encoding, time.monotonic()
    with pytest.raises(ZeroDivisionError), Encoder(tmp_path / "f.mp4", 180, 320, 24):
        1 / 0  # noqa: B018
    assert time.monotonic() - at < 120 and hang.nothing_lives() and not list(tmp_path.glob("f.mp4*"))


@needs_ffmpeg
def test_a_decoder_that_gives_no_more_frames(hang, make_video):
    film = make_video(moving(12, 180, 320))
    hang.which, hang.before = lambda cmd: "rawvideo" in cmd, f"sys.stdout.buffer.write(bytes({len(FRAME)} + 100)); sys.stdout.flush(); "
    at, got = time.monotonic(), []
    with pytest.raises(RuntimeError, match="no more frames of .* for 3 s"):
        got.extend(decode(film, 180, 320))
    assert len(got) == 1 and time.monotonic() - at < 120 and hang.nothing_lives()


@needs_ffmpeg
def test_a_look_that_hangs(hang, monkeypatch):
    monkeypatch.setenv("FRAMECRAFT_TIMEOUT_S", "4")
    hang.which = lambda cmd: "lut3d=file=look.cube:interp=tetrahedral" in cmd
    frames = ((i, f) for i, f in enumerate(moving(200, 180, 320)))
    with pytest.raises(RuntimeError, match="lut3d gave no more frames for 4 s"):
        list(grade._through(np.zeros((8, 3)), frames, 180, 320))
    assert hang.nothing_lives()


@needs_ffmpeg
def test_a_slow_caller_is_not_a_hang(monkeypatch, tmp_path, make_video):
    film = make_video(moving(40, 720, 1280))  # far more than the pipe holds, so ffmpeg has to wait for us
    n, ahead = 0, [0]
    monkeypatch.setattr(media, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + ahead[0], sleep=time.sleep))
    with Encoder(tmp_path / "f.mp4", 720, 1280, 24) as e:
        for f in decode(film, 720, 1280):
            if n == 2:
                ahead[0] += 3 * media.stall_s()
                time.sleep(1)  # the watchers look five times a second
            e.write(f.tobytes())
            n += 1
    assert n == 40 and media.probe(tmp_path / "f.mp4")["frames"] == 40


def test_only_real_children_are_found(monkeypatch):
    monkeypatch.setattr(processes, "_table", lambda: [(30, 20), (1, 0), (20, 10), (10, 1), (40, 1), (50, 10)])
    monkeypatch.setattr(processes, "_is_child", lambda pid, parent: pid != 50)  # older than the program whose number it names
    assert processes.below(10) == [20, 30] and processes.below(40) == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no ps")
def test_ps_gives_the_same_children_as_proc(monkeypatch):
    p = subprocess.Popen([sys.executable, "-c", "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(60)'])"])
    try:
        end = time.monotonic() + 30
        while not (want := processes.below(p.pid)) and time.monotonic() < end:
            time.sleep(0.05)
        monkeypatch.setattr(processes.os.path, "isdir", lambda path: False)  # macOS has no /proc
        assert len(want) == 1 and processes.below(p.pid) == want
    finally:
        media.kill_tree(p)
        p.wait(10)


def test_the_limits_are_checked(monkeypatch):
    assert (media.stall_s(), media.total_s()) == (120, 900)
    for bad in ("0", "-1", "nan", "inf", "soon", "1e9"):
        monkeypatch.setenv("FRAMECRAFT_STALL_S", bad)
        with pytest.raises(ValueError, match="FRAMECRAFT_STALL_S has to be"):
            media.stall_s()
    monkeypatch.setenv("FRAMECRAFT_TIMEOUT_S", "2.5")
    assert media.total_s() == 2.5


@needs_ffmpeg
def test_no_watcher_outlives_its_program(make_video):
    film = make_video(moving(12, 180, 320))
    before = threading.active_count()
    for _ in range(3):
        next(iter(decode(film, 180, 320)))
    end = time.monotonic() + 5
    while threading.active_count() > before and time.monotonic() < end:
        time.sleep(0.05)
    assert threading.active_count() <= before


# ---------- command lines ----------
@needs_ffmpeg
@pytest.mark.parametrize("args, which", [
    (["clip", "{film}", "--out", "{out}", "--count", "1", "--seconds", "1"], lambda c: c[-1].endswith("clip_01.mp4") and "libx264" in c),
    (["reframe", "{film}", "--out", "{out}/r.mp4", "--size", "540x960"], lambda c: c[-1].endswith("picture.mp4") and "libx264" in c),
    (["trim-silence", "{film}", "--out", "{out}"], lambda c: c[-1].endswith("film.mp4") and "libx264" in c),
    (["covers", "{film}", "--out", "{out}"], lambda c: "rawvideo" in c),
    (["structure", "{film}"], lambda c: "rawvideo" in c)], ids=lambda x: x[0] if isinstance(x, list) else "")
def test_every_tool_ends_with_one_line(hang, tmp_path, make_video, capsys, args, which):
    film = make_video(moving(48, 320, 180), audio="sine=f=300")
    hang.which, out = which, tmp_path / "out"
    at = time.monotonic()
    assert cli.main([x.format(film=film, out=out) for x in args]) == 1
    assert time.monotonic() - at < 120 and (err := one_line(capsys)) and " s" in err
    assert hang.nothing_lives() and not [p.name for p in out.rglob("*") if p.suffix in (".mp4", ".log", ".tmp", ".part")]


@pytest.mark.parametrize("content", [None, b"", b"not a film", b"[1]"])
def test_structure_with_a_wrong_file(tmp_path, capsys, content):
    f = tmp_path / "x.mp4"
    if content is not None:
        f.write_bytes(content)
    assert cli.main(["structure", str(f)]) == 1 and one_line(capsys)
    assert cli.main(["structure", "--matrix", str(f)]) == 1 and one_line(capsys)
    assert cli.main(["structure", str(f), "--policy", str(f)]) == 1 and one_line(capsys)
    assert cli.main(["structure", str(f), "--timeline", str(f)]) == 1 and one_line(capsys)


@pytest.mark.parametrize("content", [None, b"", b"{", b"[1]", b'{"subject": 3, "nothing": 1}', b"\xff\xfe\x00"])
def test_fx_with_a_wrong_file(tmp_path, capsys, content):
    f = tmp_path / "scene.json"
    if content is not None:
        f.write_bytes(content)
    assert threejs_fx.main([str(f)]) == 1 and one_line(capsys)
    f.write_text(json.dumps({}), encoding="utf-8")
    assert threejs_fx.main([str(f)]) == 0
