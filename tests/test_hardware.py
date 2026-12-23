"""Hardware encoders without the hardware: a stand-in for FFmpeg does with libx264 what the encoder should do, or breaks it on purpose."""
import json
import re
import subprocess
import sys
import time

import pytest
from conftest import moving, needs_ffmpeg
from test_assembler import cut, needs_font, tl
from test_autopilot import brief

from framecraft import cli, doctor, hardware, media
from framecraft.media import DRAFT, Codec, EncodeError, is_draft, probe, sha256_file
from framecraft.pipeline.autopilot import Autopilot
from framecraft.post import master_assembler
from framecraft.post.master_assembler import assemble
from framecraft.publish import Meta
from framecraft.publish import cli as publish_cli

REAL_CODECS = hardware.codecs  # conftest takes it away from every test
NVENC = Codec("h264_nvenc", ("-preset", "p5", "-cq", "18"))
pytestmark = needs_ffmpeg


class FakeFfmpeg:
    """bad: what goes wrong, in the test ("test:...") or in the film ("film:...")."""

    def __init__(self, monkeypatch, codec=NVENC):
        self.bad, self.used, self.real = "", [], subprocess.Popen
        monkeypatch.setattr(hardware, "codecs", lambda w, h: {codec.name: codec})
        monkeypatch.setattr(subprocess, "Popen", self.popen)

    def popen(self, cmd, *a, **k):
        cmd = list(cmd)
        if "-encoders" in cmd:
            return self.real([sys.executable, "-c", "print(' V..... h264_nvenc \\n V..... h264_vaapi ')"], *a, **k)
        if "-c:v" in cmd and (name := cmd[cmd.index("-c:v") + 1]).startswith("h264_"):
            where, _, bad = self.bad.partition(":")
            bad = bad if where == ("test" if cmd[-1].endswith("bars.mp4") else "film") else ""
            self.used.append((name, cmd))
            if bad == "dies":
                return self.real([sys.executable, "-c", "import sys; sys.stderr.write('No capable devices found'); sys.exit(1)"], *a, **k)
            i, j = cmd.index("-c:v"), cmd.index("-vf")
            note = ["-metadata", cmd[cmd.index("-metadata") + 1]] if "-metadata" in cmd else []
            cmd = [*cmd[:i], "-c:v", "libx264", "-preset", "ultrafast", "-crf", "14", *note, *(["-frames:v", "11"] if bad == "drops" else []), *cmd[j:]]
            look = cmd.index("-vf") + 1
            cmd[look] = cmd[look].replace("format=nv12,hwupload", "format=yuv420p").replace(*{
                "colours": ("format=yuv420p", "format=yuv420p,hue=h=20"), "label": ("color_primaries=bt709", "color_primaries=smpte170m"),
                "format": ("format=yuv420p", "format=yuv444p"), "black": ("format=yuv420p", "format=yuv420p,lutyuv=y=16:u=128:v=128")}.get(bad, ("", "")))
            for option in ("-init_hw_device", "-filter_hw_device"):
                if option in cmd:
                    del cmd[cmd.index(option):cmd.index(option) + 2]
        return self.real(cmd, *a, **k)


@pytest.fixture
def ffmpeg(monkeypatch):
    return FakeFfmpeg(monkeypatch)


def test_the_bars_come_back_right_from_the_encoder_of_every_film():
    assert hardware.test(media.software(), 540, 960) == ""
    assert hardware.FRAMES == 12


@pytest.mark.parametrize("bad, word", [("dies", "No capable devices"), ("drops", "11 frames"), ("format", "yuv444p"), ("label", "BT.709"), ("colours", "changes colours")])
def test_an_encoder_that_spoils_the_bars_is_not_used_and_not_remembered(ffmpeg, bad, word):
    ffmpeg.bad = f"test:{bad}"
    codec, why = hardware.choose("auto", 320, 576)
    assert codec.name == "libx264" and why.startswith("h264_nvenc: ") and word in why
    assert hardware._passed() == {}
    ffmpeg.bad = ""
    assert hardware.choose("auto", 320, 576) == (NVENC, "")


def test_the_test_runs_at_the_size_of_the_film_and_is_kept_for_seven_days(ffmpeg, monkeypatch):
    def tests():
        n = len(ffmpeg.used)
        assert hardware.choose("auto", *size)[0] == NVENC
        return len(ffmpeg.used) - n

    size = (320, 576)
    assert tests() == 1 and "320x576" in ffmpeg.used[-1][1] and tests() == 0
    size = (576, 320)
    assert tests() == 1  # another size
    monkeypatch.setattr(hardware, "driver", lambda: "driver 2")
    assert tests() == 1 and tests() == 0
    ffmpeg_path = media.tool("ffmpeg")
    monkeypatch.setattr(hardware, "run", lambda cmd, real=hardware.run, **k: subprocess.CompletedProcess(cmd, 0, b"ffmpeg version 99\n") if "-version" in cmd else real(cmd, **k))
    assert tests() == 1
    names = json.loads(max(hardware._passed(), key=hardware._passed().get))
    assert names == [ffmpeg_path, "ffmpeg version 99", "h264_nvenc", 576, 320, "driver 2"]
    now = hardware.time.time()
    monkeypatch.setattr(hardware.time, "time", lambda: now + 7 * 86400 + 60)
    assert tests() == 1
    hardware._store().write_text("[broken", encoding="utf-8")
    assert tests() == 1


def test_vaapi_names_its_own_device_and_uploads(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(hardware.sys, "platform", "linux")
        m.setenv("FRAMECRAFT_VAAPI_DEVICE", "/dev/dri/renderD129")
        codec = REAL_CODECS(320, 576)["h264_vaapi"]
    fake = FakeFfmpeg(monkeypatch, codec)
    assert hardware.test(codec, 320, 576) == ""
    cmd = fake.used[0][1]
    assert cmd.index("-init_hw_device") < cmd.index("-filter_hw_device") < cmd.index("-i")
    assert cmd[cmd.index("-init_hw_device") + 1] == "vaapi=va:/dev/dri/renderD129" and cmd[cmd.index("-filter_hw_device") + 1] == "va"
    assert cmd[cmd.index("-vf") + 1].endswith(",format=nv12,hwupload")
    monkeypatch.setenv("FRAMECRAFT_VAAPI_DEVICE", "/no/such/device")
    assert hardware.listed(320, 576) == {}


def test_doctor_reports_the_test(ffmpeg):
    ffmpeg.bad = "test:dies"
    r = doctor.hardware_encoders()[0]
    assert (r["check"], r["status"]) == ("encoder h264_nvenc", "info") and "No capable devices" in r["detail"]
    ffmpeg.bad = ""
    assert doctor.hardware_encoders()[0]["status"] == "ok"


# ---------- assemble ----------
@pytest.fixture
def timeline(make_video):
    return tl([cut("a", 0, 11, make_video(moving(12, 320, 576)))], 12, width=320, height=576)


def test_a_master_is_libx264_unless_somebody_asks(ffmpeg, timeline, tmp_path):
    r = assemble(timeline, tmp_path / "m.mp4")
    assert (r["encoder_used"], r["fallback_reason"]) == ("libx264", "") and ffmpeg.used == []
    r = assemble(timeline, tmp_path / "m.mp4", encoder="auto")
    assert (r["encoder_used"], r["fallback_reason"]) == ("h264_nvenc", "") and len(ffmpeg.used) == 2
    with pytest.raises(ValueError, match="unknown encoder"):
        assemble(timeline, tmp_path / "m.mp4", encoder="h264_nvenc")


@pytest.mark.parametrize("bad", ["dies", "drops"])
def test_an_encoder_that_fails_on_the_film_is_replaced_reported_and_tested_again(ffmpeg, timeline, tmp_path, bad):
    ffmpeg.bad = f"film:{bad}"
    r = assemble(timeline, tmp_path / "m.mp4", encoder="auto")
    assert r["encoder_used"] == "libx264" and r["fallback_reason"].startswith("h264_nvenc: ") and probe(tmp_path / "m.mp4")["frames"] == 12
    assert hardware._passed() == {} and [p.name for p in tmp_path.glob("m*")] == ["m.mp4"]


def test_other_errors_are_not_swallowed(ffmpeg, timeline, tmp_path, monkeypatch):
    film = tmp_path / "m.mp4"
    film.write_bytes(b"the film of the last run")
    short = timeline.model_copy(update={"audio": tmp_path / "s.wav"})
    media.run([media.tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "sine", "-t", "3", str(short.audio)])
    with pytest.raises(media.AudioDurationMismatchError):
        assemble(short, film, encoder="auto")
    monkeypatch.setattr(master_assembler, "_frames", lambda *a: (_ for _ in ()).throw(RuntimeError("could not decode")))
    with pytest.raises(RuntimeError, match="could not decode") as e:
        assemble(timeline, film, encoder="auto")
    assert not isinstance(e.value, EncodeError) and len(ffmpeg.used) == 2  # the test and one try, no second one with libx264
    assert film.read_bytes() == b"the film of the last run" and hardware._passed()


@needs_font
def test_contrast_without_a_solution_is_the_same_error(ffmpeg, timeline, tmp_path):
    card = master_assembler.Card(text="x", first=0, last=11, color="#757575", backing="clean_shadow")
    with pytest.raises(ValueError, match="cannot reach contrast"):
        assemble(timeline.model_copy(update={"cards": (card,)}), tmp_path / "m.mp4", encoder="auto")
    assert ffmpeg.used == []


# ---------- autopilot ----------
@needs_font
def test_drafts_are_kept_apart_from_the_film(ffmpeg, tmp_path, capsys):
    out = tmp_path / "o"
    b = brief()
    small = b.model_copy(update={"width": 720, "height": 1280})
    r = Autopilot(small, out, draft=True).run()
    last = r["stages"][-1]
    assert (r["status"], last["name"], len(r["stages"])) == ("HOLD", "draft", 8) and last["films"]["A"]["encoder_used"] == "h264_nvenc" and "cannot be published" in last["note"]
    info = probe(out / "draft_A.mp4")
    assert (info["width"], info["height"], info["frames"]) == (540, 960, 144) and probe(out / "clips/shot-02.mp4")["width"] == 720
    assert not {"film_A.mp4", "report.json", "provenance.json", "publish"} & {p.name for p in out.iterdir()}
    assert json.loads((out / "brief.json").read_text(encoding="utf-8"))["width"] == 720
    assert {re.sub(r"\.\w{8}\.part", ".part", cmd[-1].rsplit("/")[-1].rsplit("\\")[-1]) for _, cmd in ffmpeg.used} == {"bars.mp4", "draft_A.part.mp4"}  # no shot was made with it
    draft = sha256_file(out / "draft_A.mp4")
    clips = {p.name: p.stat().st_mtime_ns for p in (out / "clips").glob("*.mp4")}

    r = Autopilot(small, out).run()  # the film: the same shots, libx264, its own report
    assert r["status"] == "HOLD" and r["stages"][4]["rendered"] == [] and r["stages"][7]["films"]["A"]["encoder_used"] == "libx264"
    assert clips == {p.name: p.stat().st_mtime_ns for p in (out / "clips").glob("*.mp4")}
    film, record = sha256_file(out / "film_A.mp4"), json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    assert draft not in {a["sha256"] for a in record["assets"]} and sha256_file(out / "draft_A.mp4") == draft
    Autopilot(small, out, draft=True).run()
    assert sha256_file(out / "film_A.mp4") == film and json.loads((out / "report.json").read_text(encoding="utf-8"))["stages"][-1]["name"] == "publish"

    renamed = tmp_path / "film.mp4"  # neither a new name nor a statement about the rights gets it out
    (out / "draft_A.mp4").replace(renamed)
    (tmp_path / "meta.json").write_text(Meta(title="t").model_dump_json(), encoding="utf-8")
    capsys.readouterr()
    assert publish_cli.main(["--video", str(renamed), "--meta", str(tmp_path / "meta.json"), "--out", str(tmp_path / "p"), "--confirm-rights", "--approve-publish"]) == 1
    rows = json.loads(capsys.readouterr().out)
    assert {r["status"] for r in rows} == {"blocked"} and all("draft: made with --draft" in " ".join(r["errors"]) for r in rows)
    assert is_draft(renamed) and not is_draft(out / "film_A.mp4") and DRAFT


def test_a_draft_is_never_approved(tmp_path):
    with pytest.raises(ValueError, match="never published"):
        Autopilot(brief(), tmp_path, draft=True, approve_publish=True)
    with pytest.raises(SystemExit):
        cli.main(["autopilot", "b.json", "--draft", "--approve-publish"])


@needs_font
def test_a_failed_gate_makes_the_film_again_with_libx264_once(ffmpeg, tmp_path, monkeypatch):
    from framecraft.pipeline import autopilot
    made = []
    monkeypatch.setattr(autopilot, "assemble", lambda tl, out, real=autopilot.assemble, **k: made.append(k["encoder"]) or real(tl, out, **k))
    ffmpeg.bad = "film:black"
    r = Autopilot(brief(), tmp_path / "o", encoder="auto").run()
    film = r["stages"][7]["films"]["A"]
    assert r["status"] == "HOLD" and made == ["auto", "libx264"] and film["fails"] == [] and film["encoder_used"] == "libx264"
    assert film["fallback_reason"].startswith("h264_nvenc: a gate failed: ") and "black frames" in film["fallback_reason"]
    assert film["sha256"] == sha256_file(tmp_path / "o/film_A.mp4") and film["technical"]["black"] == []


@needs_font
def test_a_film_that_fails_with_libx264_too_stays_failed(ffmpeg, tmp_path, monkeypatch):
    from framecraft.pipeline import autopilot
    monkeypatch.setattr(autopilot.hook_gate, "run_gate", lambda *a: {"fails": ["planted"], "warnings": []})
    r = Autopilot(brief(), tmp_path / "o", encoder="auto").run()
    assert r["error_code"] == "QUALITY_GATE" and r["stages"][-1]["films"]["A"]["encoder_used"] == "libx264" and "planted" in r["stages"][-1]["films"]["A"]["fallback_reason"]


def test_only_assemble_gives_the_encoder_a_codec():
    from conftest import ROOT
    users = [p.relative_to(ROOT).as_posix() for p in (ROOT / "framecraft").rglob("*.py") if "codec=codec" in p.read_text(encoding="utf-8")]
    assert sorted(users) == ["framecraft/hardware.py", "framecraft/post/master_assembler.py"]


# ---------- reasons and store ----------
def test_the_reason_of_the_encoder_wins_over_the_time_limit(ffmpeg, monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, "TEST_S", 2)
    monkeypatch.setattr(hardware, "GRACE_S", 120)
    ready = tmp_path / "ready"
    talks, hangs = "sys.stderr.write('Driver does not support the required nvenc API version'); sys.stderr.flush(); ", ""

    def popen(cmd, *a, **k):
        if "h264_nvenc" not in cmd:
            return ffmpeg.popen(cmd, *a, **k)
        ready.unlink(missing_ok=True)
        p = ffmpeg.real([sys.executable, "-c", f"import sys, time; {says}open(sys.argv[1], 'w').close(); time.sleep(300)", str(ready)], *a, **k)
        while not ready.exists() and p.poll() is None:  # on a busy machine it starts slower than the limit is long
            time.sleep(0.05)
        return p

    monkeypatch.setattr(subprocess, "Popen", popen)
    for says, word in ((talks, "required nvenc API version"), (hangs, "gave no result within 2 s")):
        why = hardware.test(NVENC, 1080, 1920)
        assert word in why and ("gave no result" in why) == (says == hangs)


@pytest.mark.parametrize("error", [ValueError("embedded null byte"), OSError("gone"), RuntimeError("bad"), subprocess.TimeoutExpired("ffmpeg", 30)])
def test_encoders_that_cannot_be_listed_mean_libx264(monkeypatch, error):
    monkeypatch.setattr(hardware, "listed", lambda w, h: (_ for _ in ()).throw(error))
    codec, why = hardware.choose("auto", 320, 576)
    assert codec.name == "libx264" and "could not be listed" in why
    with pytest.raises(ValueError, match="unknown encoder"):  # a wrong name is still an error
        hardware.choose("h264_nvenc", 320, 576)


def test_forget_looks_at_the_encoder_and_at_nothing_else():
    def k(name, path="ffmpeg", driver="d"):
        return json.dumps([path, "ffmpeg version 8", name, 320, 576, driver])

    stay = [k("h264_qsv"), k("h264_qsv", path='C:/"h264_nvenc"/ffmpeg'), k("h264_qsv", path="h264_nvenc"), k("h264_qsv", driver="h264_nvenc")]
    hardware._store().parent.mkdir(parents=True)
    hardware._keep({x: 1.0 for x in (*stay, k("h264_nvenc"), k("h264_nvenc", path="other"), "no json", "{}", "3", "[]")})
    hardware.forget("h264_nvenc")
    assert list(hardware._passed()) == stay
