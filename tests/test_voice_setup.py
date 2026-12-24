"""framecraft voice: the installation against a repository on this machine, and the speech process with a stand-in for the model."""
import hashlib
import http.server
import json
import sys
import threading
import wave

import numpy as np
import pytest
from conftest import ROOT, needs_ffmpeg

from framecraft import cli
from framecraft.audio import breezy_runner, tts, voice_setup, voiceover
from framecraft.audio.voiceover import Segment, provider, synthesize
from framecraft.backends.base import BackendError

DATA = {"a.onnx": b"weights" * 1000, "voices/v.json": b"{}"}
FAKE = '''
import json, math, os, struct, sys, wave
open(os.environ["LOADS"], "a").write("load\\n")
print(json.dumps({"ready": True}), flush=True)
for line in sys.stdin.buffer:
    job = json.loads(line)
    if job["text"] == "crash":
        sys.exit("the model fell over")
    if job["text"] == "refuse":
        print(json.dumps({"error": "ValueError: no"}), flush=True)
        continue
    with wave.open(job["out"], "wb") as f:
        f.setparams((1, 2, 22050, 0, "NONE", ""))
        f.writeframes(b"".join(struct.pack("<h", int(9000 * math.sin(i / 9))) for i in range(9000)))
    print(json.dumps({"seconds": 0.4, "voice": job["voice"]}), flush=True)
'''


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A state folder with Chinese characters and a space in its path, a stand-in for the runner, and no other voice."""
    state = tmp_path / "使用者 小明"
    runner = tmp_path / "執行 fake.py"
    runner.write_text(FAKE, encoding="utf-8")
    monkeypatch.setenv("FRAMECRAFT_STATE_DIR", str(state))
    monkeypatch.setenv("LOADS", str(tmp_path / "loads"))
    for e in ("FRAMECRAFT_TTS_COMMAND", "FRAMECRAFT_KOKORO_PYTHON"):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setattr(tts, "BREEZY_RUNNER", runner)
    monkeypatch.setattr(voice_setup, "FILES", {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in DATA.items()})
    monkeypatch.setattr(voice_setup, "python", lambda: __import__("pathlib").Path(sys.executable))
    monkeypatch.setattr(voice_setup, "environment", lambda: None)
    yield state / "voice"
    tts.close_engine()


@pytest.fixture
def repository(monkeypatch):
    """A web server that counts its requests. cut: it stops after this many bytes of a file."""
    class Handler(http.server.BaseHTTPRequestHandler):
        seen, cut, files = [], None, dict(DATA)

        def do_GET(self):
            data, start = self.files[self.path[1:]], int((self.headers.get("Range") or "bytes=0-")[6:-1])
            self.seen.append((self.path[1:], start))
            self.send_response(206 if start else 200)
            self.end_headers()
            self.wfile.write(data[start:][:self.cut])

        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(voice_setup, "SOURCE", f"http://127.0.0.1:{server.server_port}/")
    yield Handler
    server.shutdown()
    server.server_close()


def seg(text, **kw):
    return Segment(**{"id": "a", "shot_id": "s", "text": text} | kw)


def test_nothing_is_downloaded_before_somebody_agrees(home, repository, capsys, monkeypatch):
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    assert cli.main(["voice", "install"]) == 1
    text = capsys.readouterr()
    assert repository.seen == [] and not home.exists() and "--yes" in text.err
    assert all(licence in text.out and url in text.out for _, licence, url in voice_setup.LICENCES)


@needs_ffmpeg
def test_install_speak_and_remove(home, repository, capsys, tmp_path):
    assert cli.main(["voice", "install", "--yes"]) == 0 and voice_setup.installed()
    assert (home / "model/voices/v.json").read_bytes() == b"{}" and not list(home.rglob("*.part")) and not (home / "test.wav").exists()
    asked = len(repository.seen)
    assert cli.main(["voice", "install", "--yes"]) == 0 and len(repository.seen) == asked
    assert cli.main(["voice", "say", "你好", "--out", str(tmp_path / "x.wav")]) == 0
    with wave.open(str(tmp_path / "x.wav")) as f:
        assert f.getframerate() == 48000 and np.abs(np.frombuffer(f.readframes(f.getnframes()), "<i2")).max() > 5000
    capsys.readouterr()
    assert cli.main(["voice", "list"]) == 0 and json.loads(capsys.readouterr().out)["installed"] is True
    assert cli.main(["voice", "remove"]) == 0 and not home.exists() and not voice_setup.installed()


def test_a_file_with_another_content_is_deleted(home, repository, capsys):
    repository.files = DATA | {"a.onnx": b"x" * len(DATA["a.onnx"])}
    assert cli.main(["voice", "install", "--yes"]) == 1
    assert "SHA-256" in capsys.readouterr().err and not [f for f in home.rglob("*") if f.is_file()] and not voice_setup.installed()


@needs_ffmpeg
def test_a_download_that_broke_off_goes_on(home, repository, capsys):
    repository.cut = 3000
    assert cli.main(["voice", "install", "--yes"]) == 1 and "again" in capsys.readouterr().err and not voice_setup.installed()
    repository.cut = None
    assert cli.main(["voice", "install", "--yes"]) == 0
    assert repository.seen[:2] == [("a.onnx", 0), ("a.onnx", 3000)] and (home / "model/a.onnx").read_bytes() == DATA["a.onnx"]


def test_a_voice_that_cannot_speak_here_does_not_count_as_installed(home, repository, capsys, monkeypatch):
    monkeypatch.setattr(tts.BreezyVoiceTTSProvider, "_make", lambda self, *a: None)
    assert cli.main(["voice", "install", "--yes"]) == 1 and "wrote no sound file" in capsys.readouterr().err and not voice_setup.installed()


@pytest.fixture
def ready(home):
    home.mkdir(parents=True)
    (home / "installed.json").write_text(json.dumps({"version": voice_setup.version()}), encoding="utf-8")
    return home


@needs_ffmpeg
def test_five_segments_load_the_model_once_and_finished_ones_need_no_engine(ready, tmp_path, monkeypatch):
    loads = tmp_path / "loads"
    for i in range(5):
        assert provider(s := seg(f"第{i}段旁白", id=f"s{i}")).name == "breezyvoice"
        synthesize(s, tmp_path / "voice")
    assert loads.read_text().count("load") == 1
    tts.close_engine()
    monkeypatch.setattr(tts, "Engine", lambda *a: pytest.fail("a finished segment was spoken again"))
    synthesize(seg("第0段旁白", id="s0"), tmp_path / "voice")


@needs_ffmpeg
def test_a_crash_and_a_refusal_are_errors_and_the_next_text_works(ready, tmp_path):
    p, out = tts.BreezyVoiceTTSProvider(), tmp_path / "x.wav"
    with pytest.raises(BackendError, match="breezyvoice: ended with code 1: the model fell over"):
        p.speak("crash", out)
    with pytest.raises(BackendError, match="breezyvoice: ValueError: no"):
        p.speak("refuse", out)
    assert not out.exists()
    p.speak("ok", out)
    assert (tmp_path / "loads").read_text().count("load") == 2


def test_an_engine_that_hangs_is_stopped(tmp_path):
    e = tts.Engine([sys.executable, "-c", "import time; time.sleep(60)"], "slow")
    e.process.wait = lambda t=None, w=e.process.wait: w(0.1 if t else None)
    with pytest.raises(BackendError, match="slow: no result after 0.2 s"):
        e.answer(0.2)
    assert e.process.poll() is not None


@pytest.mark.parametrize("text", ["こんにちは", "안녕하세요", "Привет", "déjà vu", "ㄅㄆㄇ"])
def test_other_languages_are_refused_instead_of_silent(ready, tmp_path, text):
    with pytest.raises(BackendError, match="Mandarin and English"):
        tts.BreezyVoiceTTSProvider().speak(text, tmp_path / "x.wav")
    assert not (tmp_path / "x.wav").exists() and not (tmp_path / "loads").exists()


def test_without_any_voice_the_error_names_the_command(home):
    with pytest.raises(BackendError, match="framecraft voice install"):
        provider(seg("你好"))
    with pytest.raises(BackendError, match="framecraft voice install"):
        voiceover.provider(seg("你好", provider="breezyvoice")).speak("你好", home / "x.wav")
    assert "no voice nobody" in tts.BreezyVoiceTTSProvider().errors("nobody")[1]


def test_the_pinned_packages_have_hashes():
    lines = (ROOT / "framecraft/audio/voice_requirements.txt").read_text(encoding="utf-8")
    assert {"onnxruntime", "numpy"} <= {x.split("==")[0] for x in lines.splitlines() if "==" in x and not x.startswith((" ", "#"))}
    assert all("--hash=sha256:" in x for x in lines.split("==")[1:])


def test_the_default_voice_is_part_of_the_package_and_has_the_shape_the_model_needs(tmp_path):
    assert tts.DEFAULT_VOICE in voice_setup.VOICES and voice_setup.OWN_VOICE.stem == tts.DEFAULT_VOICE
    engine = breezy_runner.Breezy.__new__(breezy_runner.Breezy)
    engine.folder, engine.voices = tmp_path, {}
    v = engine.voice(tts.DEFAULT_VOICE)
    assert len(v["embedding"]) == 192 and len(v["llm_spk"]) == breezy_runner.WIDTH and v["feat"].shape == (breezy_runner.MEL, v["prompt_frames"])
    assert v["prompt_frames"] == len(v["prompt_speech_token"]) * breezy_runner.RATE // (50 * breezy_runner.HOP) and all(isinstance(t, int) for t in v["prompt_text"])


# ---------- text of the model ----------
@pytest.mark.parametrize("text,said", [
    ("3個", "三個"), ("10天", "十天"), ("成長12.5%", "成長百分之十二點五"), ("共1,024位", "共一千零二十四位"), ("2026年", "二零二六年"),
    ("20,000元", "二萬元"), ("100300", "100300"),
    ("一共100300元", "一共十萬零三百元"), ("打0912345678", "打零九一二三四五六七八"), ("第110號", "第一百一十號"),
    ("only 3 words", "only 3 words"), ("0度", "零度"), ("v3.5版", "v三點五版")])
def test_numbers_are_read_in_chinese(text, said):
    assert breezy_runner.readable(text) == said


def test_long_texts_are_cut_at_punctuation_and_lose_nothing():
    text = "今天天氣很好，" * 12 + "我們出門吧。真的嗎？Yes. It is 3.5 km away.\n「好！」"
    got = breezy_runner.parts(text)
    assert max(map(breezy_runner.size, got)) <= breezy_runner.LONGEST and breezy_runner.parts("。，！") == []
    assert [c for c in "".join(got) if c.isalnum()] == [c for c in text if c.isalnum()]
