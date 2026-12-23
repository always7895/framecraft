"""The low memory profile: when it is chosen, what it changes and what it must not change."""
import json
import os
import threading

import pytest
from conftest import moving, needs_ffmpeg
from test_assembler import needs_font

from framecraft import cli, media, memory
from framecraft.audio.asr import FasterWhisperAligner
from framecraft.backends.base import BackendError
from framecraft.media import Encoder, probe
from framecraft.pipeline import autopilot
from framecraft.pipeline.autopilot import DEMO, Autopilot, Brief
from framecraft.qa import structure_gate, vqa_gate

GIB = 1024**3


@pytest.mark.parametrize("host, limit, low, usable", [
    (16 * GIB, str(3 * GIB) + "\n", True, 3 * GIB), (16 * GIB, "max\n", False, 16 * GIB), (16 * GIB, None, False, 16 * GIB), (4 * GIB, "max", True, 4 * GIB),
    (4 * GIB, str(64 * GIB), True, 4 * GIB), (16 * GIB, str(6 * GIB), True, 6 * GIB), (16 * GIB, str(6 * GIB + 1), False, 6 * GIB + 1), (None, None, False, None),
    (None, str(2 * GIB), True, 2 * GIB)])
def test_auto_takes_the_smaller_of_host_and_container(host, limit, low, usable, tmp_path, monkeypatch):
    """A container of 3 GB on a runner of 16 GB still sees 16 GB of physical memory."""
    if limit is not None:
        (tmp_path / "memory.max").write_text(limit, encoding="ascii")
    monkeypatch.setattr(memory, "CGROUP", tmp_path / "memory.max")
    monkeypatch.setattr(memory, "host", lambda: host)
    monkeypatch.setattr(memory, "_low", None)
    assert memory.usable() == usable and memory.low() is low
    assert memory.use("auto") is low and memory.use("low") is True and memory.low() and memory.use("standard") is False and not memory.low()
    with pytest.raises(ValueError, match="unknown memory profile"):
        memory.use("tiny")


def test_host_memory_is_read_on_this_system():
    assert memory.host() > GIB // 2


def test_doctor_shows_the_profile(monkeypatch, tmp_path, capsys):
    (tmp_path / "memory.max").write_text(str(GIB // 2), encoding="ascii")
    monkeypatch.setattr(memory, "CGROUP", tmp_path / "memory.max")
    for args, word in ((["--memory-profile", "standard"], "standard"), (["--memory-profile", "low"], "low"), ([], "low")):
        cli.main(["doctor", "--json", *args])
        row = next(r for r in json.loads(capsys.readouterr().out)["checks"] if r["check"] == "memory")
        assert row["detail"] == f"profile {word}, 0.5 GiB usable, limited by the container"


@needs_ffmpeg
def test_low_limits_ffmpeg_and_nothing_else(tmp_path, monkeypatch):
    seen, real = [], media.subprocess.Popen
    monkeypatch.setattr(media.subprocess, "Popen", lambda cmd, **kw: (seen.append(cmd), real(cmd, **kw))[1])
    for low in (False, True):
        monkeypatch.setattr(memory, "_low", low)
        with Encoder(tmp_path / "f.mp4", 180, 320, 24) as e:
            for f in moving(3, 180, 320):
                e.write(f.tobytes())
        assert len(list(media.decode(tmp_path / "f.mp4", 180, 320))) == 3
    (enc, dec), (low_enc, low_dec) = seen[:2], seen[2:]
    at = low_enc.index("-threads")
    assert low_enc[at:at + 4] == ["-threads", "2", "-rc-lookahead", "10"] and low_enc[:at] + low_enc[at + 4:] == enc
    at = low_dec.index("-threads")
    assert at < low_dec.index("-i") and low_dec[:at] + low_dec[at + 2:] == dec


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("profile", ["low", "standard"])
def test_low_makes_films_and_gates_one_after_the_other_at_full_size(profile, tmp_path, monkeypatch, capsys):
    busy, most, lock = {"film": 0, "gate": 0}, {"film": 0, "gate": 0}, threading.Lock()

    def watch(kind, fn):
        def run(*a, **kw):
            with lock:
                busy[kind] += 1
                most[kind] = max(most[kind], busy[kind])
            try:
                return fn(*a, **kw)
            finally:
                with lock:
                    busy[kind] -= 1
        return run

    monkeypatch.setattr(autopilot, "assemble", watch("film", autopilot.assemble))
    for gate in (vqa_gate, structure_gate):
        monkeypatch.setattr(gate, "run_gate", watch("gate", gate.run_gate))
    assert cli.main(["autopilot", "--demo", "--ab", "--memory-profile", profile, "--out", str(tmp_path / "o")]) == 0
    printed = capsys.readouterr().out
    assert ("memory profile low" in printed) == (profile == "low")
    assert max(most.values()) == 1 if profile == "low" else most["film"] == 2
    report = (tmp_path / "o/report.json").read_text(encoding="utf-8")
    assert "memory" not in report and "assumed_color" not in report  # the files of an old brief have no new fields
    for v in "AB":
        info = probe(tmp_path / f"o/film_{v}.mp4")
        assert (info["width"], info["height"], info["frames"]) == (540, 960, 144)


@needs_ffmpeg
def test_low_assembles_the_master_at_full_size(tmp_path, make_video):
    clip = make_video(moving(6, 1080, 1920))
    (tmp_path / "t.json").write_text(json.dumps({"total_frames": 6, "cuts": [{"id": "a", "first": 0, "last": 5, "source": str(clip)}]}), encoding="utf-8")
    assert cli.main(["assemble", str(tmp_path / "t.json"), "--memory-profile", "low", "--out", str(tmp_path / "m.mp4")]) == 0
    assert memory.low() and (probe(tmp_path / "m.mp4")["width"], probe(tmp_path / "m.mp4")["height"]) == (1080, 1920)


FAKE_WHISPER = """
import os, types
class WhisperModel:
    def __init__(self, name, **kw):
        open(os.environ["FAKE_LOG"], "w").write(f"{os.getpid()} {name}")
        print("a library that talks")
    def transcribe(self, audio, **kw):
        return iter([types.SimpleNamespace(words=[types.SimpleNamespace(word=w, start=i, end=i + 1) for i, w in enumerate("水面")])]), None
"""


@needs_ffmpeg
def test_low_recognizes_speech_in_a_process_that_ends(tmp_path, monkeypatch, make_video):
    (tmp_path / "faster_whisper.py").write_text(FAKE_WHISPER, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "log"))
    sound = make_video(moving(48, 64, 64), audio="sine")
    monkeypatch.setattr(memory, "_low", True)
    got = FasterWhisperAligner("tiny").words("水面", sound, "s1")
    pid, name = (tmp_path / "log").read_text().split()
    assert [w.word for w in got] == ["水", "面"] and {w.segment_id for w in got} == {"s1"} and int(pid) != os.getpid() and name == "tiny"
    with pytest.raises(BackendError, match="right recording"):
        FasterWhisperAligner("tiny").words("完全不同的一句話", sound)
    (tmp_path / "faster_whisper.py").write_text("raise SystemExit(9)", encoding="utf-8")
    with pytest.raises(BackendError, match="ended with code 9"):
        FasterWhisperAligner("tiny").words("水面", sound)


@needs_ffmpeg
@needs_font
def test_the_report_says_which_colours_were_assumed(tmp_path, make_video):
    clip = tmp_path / "hd.mp4"
    media.run([media.tool("ffmpeg"), "-v", "error", "-y", "-i", str(make_video(moving(36, 720, 1280))), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-vf",
               "setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown", str(clip)])
    b = json.loads(DEMO.read_text(encoding="utf-8"))
    b["shots"][0] = {"picture": "p", "cause": "c", "seconds": 1, "source": str(clip)}
    pilot = Autopilot(Brief.model_validate(b), tmp_path / "o")
    pilot.out.mkdir()
    pilot.resolve()
    pilot.route()
    pilot.storyboard()
    pilot.plan()
    for _ in range(2):  # also when the conversion is reused
        assert pilot.render()["assumed_color"] == {"shot-02": {"colorspace": "bt709", "color_primaries": "bt709", "color_trc": "bt709"}}
