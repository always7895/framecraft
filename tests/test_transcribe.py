"""framecraft transcribe with a stand-in for the speech model: what it hears becomes a words.json that every other tool takes."""
import json
import sys
import types

import numpy as np
import pytest
from conftest import needs_ffmpeg

from framecraft import cli
from framecraft.audio import transcribe
from framecraft.audio.asr import RATE, FasterWhisperAligner
from framecraft.audio.words import Words
from framecraft.backends.base import BackendError
from framecraft.clip.silence import Run, retime
from framecraft.media import run, tool

TALK = [(" 今天的 AI 影片，", [(" 今天", 0.2, 0.5), ("的", 0.5, 0.6), (" AI", 0.6, 1.0), (" 影片，", 1.0, 1.4)]),
        ("  ", [(" ", 1.4, 1.4)]),
        (" 我們開始吧。", [("我們", 1.3, 1.3), ("開始", 1.6, 1.9), ("吧。", 1.9, 9.0)])]


class Heard:
    """What faster-whisper returns."""

    def __init__(self, parts):
        self.parts, self.asked = parts, {}

    def transcribe(self, sound, **kw):
        self.asked = kw
        return (types.SimpleNamespace(text=t, words=[types.SimpleNamespace(word=w, start=a, end=b) for w, a, b in ws]) for t, ws in self.parts), None


def loud(seconds):
    return np.full(round(seconds * RATE), 0.1, np.float32)


@pytest.fixture
def film(tmp_path):
    out = tmp_path / "錄音 1.mp4"
    run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=180x320:r=24:d=3", "-f", "lavfi", "-i", "sine=300:d=3", "-pix_fmt", "yuv420p", str(out)])
    return out


def test_times_rise_and_stay_inside_the_recording_and_the_text_is_kept():
    words = transcribe.recognize(model := Heard(TALK), loud(3), "zh")
    assert [w.word for w in words.words] == ["今", "天", "的 ", "AI ", "影", "片，", "我", "們", "開", "始", "吧。"]
    assert all(w.end_s > w.start_s for w in words.words) and all(b.start_s >= a.end_s for a, b in zip(words.words, words.words[1:])) and words.words[-1].end_s <= 3
    assert [c.text for c in words.cues()] == ["今天的 AI 影片，", "我們開始吧。"]
    assert words.text_source == "recognized" and model.asked["vad_filter"] and model.asked["word_timestamps"] and model.asked["language"] == "zh"


def test_text_source_is_written_only_when_it_is_used_and_survives_a_cut():
    words = transcribe.recognize(Heard(TALK), loud(3))
    assert json.loads(words.model_dump_json())["text_source"] == "recognized" and Words.model_validate_json(words.model_dump_json()) == words
    old = Words(timing_source="manual", words=words.words)
    assert "text_source" not in json.loads(old.model_dump_json()) and old.text_source == "script"
    assert retime(words, [Run(0, 72, 0)], 24).text_source == "recognized"


def test_silence_and_no_speech_are_errors():
    with pytest.raises(ValueError, match="silent"):
        transcribe.recognize(Heard(TALK), np.zeros(RATE, np.float32))
    with pytest.raises(ValueError, match="no speech"):
        transcribe.recognize(Heard([(" ... ", [(" ...", 0, 1)])]), loud(3))


@needs_ffmpeg
def test_the_output_goes_into_the_other_tools(film, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(transcribe, "load", lambda name, agreed: Heard(TALK))
    out = tmp_path / "out"
    assert cli.main(["transcribe", str(film), "--out", str(out), "--language", "zh"]) == 0
    assert "read and correct" in json.loads(capsys.readouterr().out)["note"] and "今天的 AI 影片" in (out / "words.srt").read_text(encoding="utf-8")
    words = str(out / "words.json")
    assert cli.main(["trim-silence", str(film), "--out", str(tmp_path / "trim"), "--words", words]) == 0
    assert json.loads((tmp_path / "trim/words.json").read_text(encoding="utf-8"))["text_source"] == "recognized"
    assert cli.main(["clip", str(film), "--out", str(tmp_path / "clips"), "--words", words, "--count", "1", "--seconds", "2"]) == 0
    timeline = tmp_path / "trim/timeline.json"
    assert cli.main(["assemble", str(timeline), "--words", words, "--out", str(tmp_path / "film.mp4")]) == 0


@needs_ffmpeg
@pytest.mark.parametrize("mine", ["words.json", "words.srt"])
def test_corrected_words_are_never_overwritten_and_a_bad_file_downloads_nothing(film, tmp_path, monkeypatch, capsys, mine):
    monkeypatch.setattr(transcribe, "load", lambda name, agreed: pytest.fail("the model was loaded"))
    (tmp_path / "out").mkdir()
    (tmp_path / "out" / mine).write_text("mine", encoding="utf-8")
    assert cli.main(["transcribe", str(film), "--out", str(tmp_path / "out"), "--yes"]) == 1
    assert f"already holds {mine}" in capsys.readouterr().err and (tmp_path / "out" / mine).read_text(encoding="utf-8") == "mine"
    assert [p.name for p in (tmp_path / "out").iterdir()] == [mine]
    (tmp_path / "broken.mp4").write_bytes(b"no film")
    assert cli.main(["transcribe", str(tmp_path / "broken.mp4"), "--out", str(tmp_path / "new"), "--yes"]) == 1 and not (tmp_path / "new").exists()


@needs_ffmpeg
def test_a_silent_file_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(transcribe, "load", lambda name, agreed: Heard(TALK))
    run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "anullsrc", "-t", "1", str(tmp_path / "a.wav")])
    assert cli.main(["transcribe", str(tmp_path / "a.wav"), "--out", str(tmp_path / "out")]) == 1
    assert "silent" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_without_the_package_there_is_one_command_to_run(monkeypatch):
    monkeypatch.setattr(FasterWhisperAligner, "installed", staticmethod(lambda: False))
    with pytest.raises(BackendError, match="pip install faster-whisper"):
        transcribe.load("small", True)


def test_a_named_model_is_pinned_and_downloaded_only_after_somebody_agrees(monkeypatch, capsys, tmp_path):
    asked = []

    class Missing(Exception):
        pass

    def snapshot_download(**kw):
        asked.append(kw)
        if kw.get("local_files_only"):
            raise Missing
        return str(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", types.SimpleNamespace(LocalEntryNotFoundError=Missing))
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False, raising=False)
    with pytest.raises(BackendError, match="--yes"):
        transcribe.folder("breeze-asr-25", False)
    text = capsys.readouterr().err
    assert len(asked) == 1 and "third party" in text and "Apache-2.0" in text and " MB from https://huggingface.co/" in text
    assert transcribe.folder("breeze-asr-25", True) == str(tmp_path) and asked[-1]["revision"] == transcribe.MODELS["breeze-asr-25"].revision
    with pytest.raises(ValueError, match="folder"):
        transcribe.folder("large-v9", True)
