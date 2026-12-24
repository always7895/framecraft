"""Voice, word times, ducking and karaoke captions. No speech engine and no model is needed."""
import json
import math
import re
import subprocess
import sys
import types

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import FONT, H, W, cut, needs_font, tl
from test_autopilot import brief

from framecraft import cli, doctor
from framecraft.audio import asr, tts
from framecraft.audio.asr import FasterWhisperAligner, ScriptTimingEstimator
from framecraft.audio.tts import ExternalCLITTSProvider, KokoroSubprocessTTSProvider, PrerecordedAudioProvider, SilentStubTTSProvider
from framecraft.audio.voiceover import Ducking, Voiceover
from framecraft.audio.words import Word, Words, align_script_to_asr_words, estimate_words, join, script_lines
from framecraft.backends.base import BackendError
from framecraft.media import AudioDurationMismatchError, audio_seconds, contrast, decode, luminance, probe, run, sha256_file, tool
from framecraft.pipeline.autopilot import Autopilot, Brief
from framecraft.pipeline.timing import resolve_timing
from framecraft.post import subtitles
from framecraft.post.audio_master import duck, master
from framecraft.post.master_assembler import TARGET_CONTRAST, Card, CardLayer, assemble, captions
from framecraft.qa.structure_gate import text_contrast

SCRIPT = "他說：「AI 時代來了！」We're \"ready\" for v3.5, 100% sure."


@pytest.fixture(autouse=True)
def no_engines(monkeypatch):
    for e in ("FRAMECRAFT_TTS_COMMAND", "FRAMECRAFT_KOKORO_PYTHON"):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setattr(FasterWhisperAligner, "installed", staticmethod(lambda: False))


def sound(path, expr, seconds):
    run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", f"aevalsrc='{expr}':s=48000", "-t", str(seconds), str(path)])
    return path


def save(path, words, source="manual"):
    path.write_text(Words(timing_source=source, words=words).model_dump_json(), encoding="utf-8")
    return path


# ---------- words ----------
def test_the_words_of_a_script_are_the_script():
    lines = script_lines(SCRIPT + "\n第二行 hello  world - again")
    assert "".join(w for x in lines for w in x) == SCRIPT + "第二行 hello world - again"
    assert lines[0] == ["他", "說：", "「AI ", "時", "代", "來", "了！」"] and '"ready" ' in lines[1] and "v3.5, " in lines[1] and "100% " in lines[1]
    assert all(re.search(r"\w", w) for x in lines for w in x)  # no mark is spoken alone
    long = script_lines("光線穿過水面在池底交織成一張不斷流動的網像是活著的地圖")
    assert len(long) == 2 and abs(len(long[0]) - len(long[1])) <= 1  # no single character left over
    for bad in ("", "  \n", "……"):
        with pytest.raises(ValueError):
            script_lines(bad)


def test_alignment_shows_the_script_and_takes_only_times():
    # misheard, simplified, one word too many, one missed
    heard = [(" Frame", 0.5, 0.8), ("Kraft", 0.8, 1.1), ("让", 1.2, 1.4), ("影片", 1.4, 1.8), ("嗯", 1.8, 1.9), ("說話", 2.1, 2.5)]
    got = align_script_to_asr_words("FrameCraft 讓影片會說話，真的。", heard, "s1", 0, 4)
    assert "".join(w.word for w in got) == "FrameCraft 讓影片會說話，真的。" and not {"Kraft", "让", "嗯"} & {w.word.strip() for w in got}
    at = {w.word.strip(): (w.start_s, w.end_s) for w in got}
    assert at["FrameCraft"] == (0.5, 1.1) and at["讓"] == (1.2, 1.4) and at["影"] == (1.4, 1.6) and at["說"][0] == 2.1 and 1.8 <= at["會"][0] < at["會"][1] <= 2.1
    assert at["真"][0] == 2.5 and at["的。"][1] == 4 and {w.segment_id for w in got} == {"s1"}


@pytest.mark.parametrize("heard", [
    [("one", 0, 0), ("four", 0, 0.1)], [("four", 0.5, 0.2), ("one", 0.1, 9)], [("banana", 1, 2)], [("one two three four", 0, 1)], [("four", 0, 0.05)]])
def test_alignment_stays_in_order_and_inside_the_sound_for_any_recognition(heard):
    got = align_script_to_asr_words("One, two - three four!", heard, end_s=2.0)
    assert [w.word for w in got] == ["One, ", "two - ", "three ", "four!"]
    Words(timing_source="faster_whisper", words=got)  # raises when words overlap
    assert got[0].start_s >= 0 and got[-1].end_s <= 2.0 and all(w.end_s - w.start_s >= 0.0499 for w in got)


def test_words_json_contract():
    w = [Word(word=x, start_s=i, end_s=i + 1, segment_id="a", line_idx=i // 2) for i, x in enumerate(["Hello", "world", "你", "好"])]
    d = json.loads(Words(timing_source="manual", words=w).model_dump_json())
    assert set(d) == {"schema_version", "timing_source", "words"} and set(d["words"][0]) == {"word", "start_s", "end_s", "segment_id", "line_idx"}
    cues = Words.model_validate(d).cues()
    assert [c.text for c in cues] == ["Hello world", "你好"] and cues[0].end_s == 2 and cues[1].end_s == 4.25 and join(["a", "b "]) == "a b"
    for bad in ({"timing_source": "guess"}, {"words": []}, {"words": [d["words"][1], d["words"][0]]}, {"schema_version": 2}):
        with pytest.raises(ValidationError):
            Words.model_validate(d | bad)


def test_estimate_gives_long_words_and_pauses_more_time():
    a, b, c = estimate_words("Hi, extraordinary day", "s", 1.0, 5.0)
    assert a.start_s == 1 and c.end_s == 5 and b.end_s - b.start_s > 2 * (a.end_s - a.start_s) and b.start_s > a.end_s


@needs_ffmpeg
def test_estimate_starts_with_the_sound_and_says_that_it_is_one(tmp_path):
    wav = sound(tmp_path / "a.wav", "0.3*sin(2*PI*300*t)*between(t,0.5,1.5)", 2.5)
    e = ScriptTimingEstimator()
    got = e.words("光線彎曲", wav)
    assert e.timing_source == "script_estimated" and abs(got[0].start_s - 0.5) < 0.02 and abs(got[-1].end_s - 1.5) < 0.02


@needs_ffmpeg
def test_faster_whisper_is_optional_and_its_text_is_not_shown(tmp_path, monkeypatch):
    wav = sound(tmp_path / "a.wav", "0.3*sin(2*PI*300*t)", 2)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(BackendError, match="pip install faster-whisper"):
        FasterWhisperAligner().words("水面", wav)
    heard = [types.SimpleNamespace(word=x, start=a, end=a + 0.5) for x, a in (("在", 0.2), ("此", 0.7), ("底", 1.2))]

    class Model:
        def __init__(self, name, **kw):
            assert kw["device"] == "cpu"

        def transcribe(self, audio, **kw):
            assert len(audio) == 32000 and kw == {"language": "zh", "word_timestamps": True}
            return iter([types.SimpleNamespace(words=heard)]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=Model))
    got = FasterWhisperAligner().words("在池底", wav)
    assert [(w.word, w.start_s) for w in got] == [("在", 0.2), ("池", 0.7), ("底", 1.2)]
    with pytest.raises(BackendError, match="right recording"):
        FasterWhisperAligner().words("完全不同的一句話", wav)


# ---------- providers ----------
FAKE_TTS = """import sys, wave
open(sys.argv[1] + ".txt", "w", encoding="utf-8").write("|".join(sys.argv[2:]))
f = wave.open(sys.argv[1], "wb"); f.setnchannels(1); f.setsampwidth(2); f.setframerate(22050); f.writeframes(b"\\0\\x10" * 11025); f.close()
"""


@needs_ffmpeg
def test_external_command_gets_the_text_as_one_argument_and_no_shell(tmp_path, monkeypatch):
    real, seen = subprocess.run, []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: (seen.append((cmd, kw)), real(cmd, **kw))[1])
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE_TTS, encoding="utf-8")
    text = '看 "這裡" & echo hacked > x.txt; $(whoami) `id` %PATH% {voice} {out_wav}'
    p = ExternalCLITTSProvider([sys.executable, str(fake), "{out_wav}", "--text={text}", "-v", "{voice}", "--rate={speed}"])
    out = p.speak(text, tmp_path / "語音" / "a.wav", "amy", 1.25)
    assert (out.parent / "a.raw.wav.txt").read_text(encoding="utf-8").split("|") == [f"--text={text}", "-v", "amy", "--rate=1.25"]
    assert probe_audio(out) == (48000, 1) and abs(audio_seconds(out) - 0.5) < 0.01 and not (out.parent / "a.raw.wav").exists()
    assert seen and all(isinstance(cmd, list) and not kw.get("shell") for cmd, kw in seen)


def probe_audio(path):
    import wave
    with wave.open(str(path)) as f:
        return f.getframerate(), f.getnchannels()


def test_no_source_file_uses_a_shell():
    for f in (ROOT / "framecraft").rglob("*.py"):
        assert not re.search(r"shell\s*=\s*True|os\.system|os\.popen", f.read_text(encoding="utf-8")), f


def test_external_command_problems_are_named(tmp_path, monkeypatch):
    def errors(command, *a):
        return " ".join(ExternalCLITTSProvider(command).errors(*a))

    assert "FRAMECRAFT_TTS_COMMAND" in errors(None) and "no {out_wav}" in errors([sys.executable, "{text}"]) and "not found" in errors(["no-such-tts", "{text}", "{out_wav}"])
    assert "needs a voice" in errors([sys.executable, "{text}{out_wav}{voice}"]) and "no {speed}" in errors([sys.executable, "{text}{out_wav}"], "", 1.5)
    batch = tmp_path / "say.cmd"
    batch.write_text("@echo off")
    monkeypatch.setattr(tts.shutil, "which", lambda x: str(batch))
    assert "cannot take text safely" in errors(["say", "{text}", "{out_wav}"])
    monkeypatch.undo()
    with pytest.raises(BackendError, match="take for an option"):
        ExternalCLITTSProvider([sys.executable, "{text}", "{out_wav}"]).speak("--help me", tmp_path / "a.wav")
    with pytest.raises(BackendError, match="ended with code 3"):
        ExternalCLITTSProvider([sys.executable, "-c", "import sys; sys.exit(3)", "{text}{out_wav}"]).speak("x", tmp_path / "a.wav")
    with pytest.raises(BackendError, match="wrote no sound"):
        ExternalCLITTSProvider([sys.executable, "-c", "", "{text}{out_wav}"]).speak("x", tmp_path / "a.wav")
    monkeypatch.setenv("FRAMECRAFT_STATE_DIR", str(tmp_path))
    (tmp_path / "voice.json").write_text(json.dumps({"tts_command": ["mine", "{text}"], "kokoro_python": "py"}))
    assert ExternalCLITTSProvider().command == ["mine", "{text}"] and KokoroSubprocessTTSProvider().python == "py"
    monkeypatch.setenv("FRAMECRAFT_TTS_COMMAND", '["other", "{text}"]')
    assert ExternalCLITTSProvider().command[0] == "other"


@needs_ffmpeg
def test_kokoro_runs_in_its_own_process(tmp_path, monkeypatch):
    text = "; ".join(KokoroSubprocessTTSProvider().errors("af_heart"))
    assert "pip install kokoro" in text and "FRAMECRAFT_KOKORO_PYTHON" in text
    assert "does not exist" in KokoroSubprocessTTSProvider(str(tmp_path / "none")).errors("af_heart")[0]
    p = KokoroSubprocessTTSProvider(sys.executable)
    assert p.errors("af_heart") == [] and "af_heart" in p.errors("../../evil.pt")[0]
    with pytest.raises(BackendError, match="No module named 'kokoro'"):  # the environment is there, the package is not
        p.speak("hi", tmp_path / "a.wav", "af_heart")
    # the runner itself, with a stand-in for the package
    fake = tmp_path / "env"
    fake.mkdir()
    (fake / "kokoro.py").write_text("import numpy as np\nclass KPipeline:\n def __init__(s, lang_code, repo_id): assert lang_code == 'z'\n"
                                    " def __call__(s, text, voice, speed):\n  assert (text, voice, speed) == ('你好', 'zf_xiaobei', 1.5)\n"
                                    "  yield '', '', np.full(12000, .2)\n", encoding="utf-8")
    runner = tmp_path / "runner.py"
    runner.write_text(f"import sys; sys.path.insert(0, {str(fake)!r})\n" + tts.RUNNER.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(tts, "RUNNER", runner)
    assert abs(audio_seconds(p.speak("你好", tmp_path / "b.wav", "zf_xiaobei", 1.5)) - 0.5) < 0.01


def test_no_speech_engine_is_a_dependency_or_an_import():
    import tomllib
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not re.search("kokoro|espeak|mmaudio|f5-tts|whisper", json.dumps([project["dependencies"], project["optional-dependencies"]]).lower())
    code = ("import sys, framecraft.cli, framecraft.audio.voiceover, framecraft.pipeline.autopilot, framecraft.doctor as d; d.voice(); "
            "sys.exit(any(m.split('.')[0] in ('kokoro', 'faster_whisper', 'misaki', 'torch') for m in sys.modules))")
    assert subprocess.run([sys.executable, "-c", code], cwd=ROOT).returncode == 0
    users = [f.name for f in (ROOT / "framecraft").rglob("*.py") if re.search(r"^\s*(from|import) kokoro\b", f.read_text(encoding="utf-8"), re.M)]
    assert users == ["kokoro_runner.py"] and "kokoro_runner" not in "".join(
        x for f in (ROOT / "framecraft").rglob("*.py") for x in re.findall(r"^\s*(?:from|import) .*", f.read_text(encoding="utf-8"), re.M))


def test_doctor_lists_voices_as_optional(tmp_path, monkeypatch):
    rows = {r["check"]: r for r in doctor.voice()}
    assert set(rows) == {"voice external", "voice kokoro", "voice breezyvoice", "voice faster-whisper"}
    assert all(r["status"] == "info" and "optional, skipped" in r["detail"] and r["fix"] for r in rows.values())
    monkeypatch.setenv("FRAMECRAFT_KOKORO_PYTHON", str(tmp_path / "private-name"))
    monkeypatch.setenv("FRAMECRAFT_TTS_COMMAND", json.dumps([sys.executable, "{text}", "{out_wav}"]))
    rows = {r["check"]: r for r in doctor.voice()}
    assert rows["voice kokoro"]["status"] == "warning" and rows["voice external"]["status"] == "ok" and "private-name" not in json.dumps(rows)


# ---------- sound ----------
def tone(path, hz, a, b):
    """Level in dB of one frequency between two times."""
    raw = run([tool("ffmpeg"), "-v", "error", "-i", str(path), "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]).stdout
    x = np.frombuffer(raw, "<f4")[round(a * 16000):round(b * 16000)].astype(np.float64)
    return 20 * math.log10(abs(np.sum(x * np.exp(-2j * np.pi * hz * np.arange(len(x)) / 16000))) / len(x) * 2 + 1e-12)


@needs_ffmpeg
def test_music_steps_back_while_somebody_speaks(tmp_path):
    """Measured in the mix itself: music at 220 Hz, voice at 1 kHz from 2 to 4 s."""
    bed, voice = sound(tmp_path / "bed.wav", "0.3*sin(2*PI*220*t)", 6), sound(tmp_path / "voice.wav", "0.05*sin(2*PI*1000*t)*between(t,2,4)", 5)
    r = duck(bed, voice, tmp_path / "mix.wav", 6)
    before, under, after = (tone(tmp_path / "mix.wav", 220, a, a + 1) for a in (0.5, 2.5, 4.9))
    print(f"ducked by {before - under:.2f} dB, reported {r['ducked_db']} dB")
    assert before - under > 9 and abs(after - before) < 1 and abs(before - under - r["ducked_db"]) < 1.5
    assert tone(tmp_path / "mix.wav", 1000, 2.5, 3.5) > under + 10 and abs(audio_seconds(tmp_path / "mix.wav") - 6) < 0.01
    x = np.frombuffer(run([tool("ffmpeg"), "-v", "error", "-i", str(tmp_path / "mix.wav"), "-af", "lowpass=f=400,highpass=f=3000", "-ac", "1",
                           "-ar", "16000", "-f", "f32le", "-"]).stdout, "<f4")
    assert np.abs(x[1600:-1600]).max() < 0.01  # a click would leave energy far away from the tone
    done = master(tmp_path / "mix.wav", tmp_path / "master.wav", max_peak=-2.0)
    assert abs(done["lufs"] + 14) <= 0.5 and done["true_peak"] <= -2.0
    assert tone(tmp_path / "master.wav", 220, 0.5, 1.5) - tone(tmp_path / "master.wav", 220, 2.5, 3.5) > 7

    gentle = duck(bed, voice, tmp_path / "gentle.wav", 6, Ducking(ratio=1.5))
    assert 2 < gentle["ducked_db"] < r["ducked_db"] - 3
    silent = duck(bed, sound(tmp_path / "none.wav", "0", 6), tmp_path / "s.wav", 6)
    assert silent["ducked_db"] is None and abs(tone(tmp_path / "s.wav", 220, 2.5, 3.5) - before) < 0.1
    assert duck(None, voice, tmp_path / "alone.wav", 6)["ducked_db"] is None and abs(audio_seconds(tmp_path / "alone.wav") - 6) < 0.01
    short = sound(tmp_path / "short.wav", "0.3*sin(2*PI*220*t)", 1.5)
    duck(short, voice, tmp_path / "looped.wav", 6, loop=True)
    assert tone(tmp_path / "looped.wav", 220, 5, 5.9) > -25
    with pytest.raises(AudioDurationMismatchError, match="lasts 5.00 s, the film 4.00 s"):
        duck(bed, voice, tmp_path / "x.wav", 4)


# ---------- captions ----------
def spoken(text="光線穿過水面 draws a net", a=0.0, b=1.0, segment="s"):
    return tuple(estimate_words(text, segment, a, b))


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("style", ["edge_band", "clean_shadow", "box"])
@pytest.mark.parametrize("color, highlight", [("#FFFFFF", "#FFC83D"), ("#1A1C1E", "#7A1020")])
def test_both_karaoke_colours_keep_wcag_after_yuv420p(style, color, highlight, make_video, tmp_path):
    shade = 60 if color == "#FFFFFF" else -40
    v = make_video([np.clip(f.astype(int) + shade, 0, 255).astype(np.uint8) for f in moving(24, W, H)])
    words = save(tmp_path / "words.json", spoken())
    cards = [Card(mode="karaoke", words=words, first=0, last=23, position=p, backing=style, color=color, highlight_color=highlight, size=0.08) for p in ("top", "center", "bottom")]
    t, out = tl([cut("a", 0, 23, v)], 24, cards=cards), tmp_path / "m.mp4"
    assert all(c["contrast"] >= TARGET_CONTRAST for c in assemble(t, out, FONT)["cards"]) and probe(out)["pix_fmt"] == "yuv420p"
    got = text_contrast(out, t, FONT)
    print(style, color, highlight, got)
    assert set(got) == {"top", "center", "bottom", "karaoke_text", "karaoke_highlight"} and min(got.values()) >= 4.5, got


@needs_ffmpeg
@needs_font
def test_the_spoken_word_and_no_other_has_the_second_colour(make_video, tmp_path):
    words = save(tmp_path / "words.json", [Word(word=x, start_s=i / 4, end_s=(i + 1) / 4, segment_id="s") for i, x in enumerate(["One ", "two ", "水"])])
    t = tl([cut("a", 0, 23, make_video([np.full((H, W, 3), 20, np.uint8)] * 24))], 24, cards=[Card(mode="karaoke", words=words, first=0, last=23, size=0.1)])
    assemble(t, tmp_path / "m.mp4", FONT)
    ((card, shown),) = captions(t.cards[0], 24)
    layer = CardLayer(card, t, FONT, shown)
    for i, f in enumerate(decode(tmp_path / "m.mp4", W, H)):
        for k, spot in enumerate(layer.spots):
            core = layer.text[spot] > 0.98
            if i > card.last:
                assert f[spot].max() < 60  # the caption is gone
                continue
            b, g, r = (np.median(f[spot][..., c][core]) for c in range(3))
            assert (b < 140 and r > 200) if k == i // 6 else b > 220, (i, k, (r, g, b))
    assert layer.spoken(0) == 0 and layer.spoken(18) is None


@needs_font
def test_karaoke_wraps_inside_the_safe_area_and_loses_nothing():
    words = spoken("用 AI 剪接影片，making films with code 很快。")
    layer = CardLayer(Card(mode="karaoke", words="w.json", first=0, last=0, size=0.1), tl([cut("a", 0, 0)], 1), FONT, words)
    x0, y0, x1, y1 = layer.box
    assert len(layer.lines) > 1 and all(a >= x0 and b >= y0 and c <= x1 and d <= y1 for a, b, c, d in layer.lines)
    seen = np.zeros(layer.text.shape, int)
    for spot in layer.spots:
        seen[spot] += 1
        assert layer.text[spot].max() > 0.9
    assert (seen[layer.text > 0] == 1).all()  # every glyph pixel belongs to exactly one word


@needs_font
def test_a_highlight_that_cannot_be_read_is_refused():
    t = tl([cut("a", 0, 0)], 1)
    noise = [np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)]
    with pytest.raises(ValueError, match="highlight #767676"):
        CardLayer(Card(mode="karaoke", words="w.json", first=0, last=0, highlight_color="#767676"), t, FONT, spoken()).solve(noise)
    white, both = (CardLayer(Card(mode="karaoke", words="w.json", first=0, last=0, highlight_color=c), t, FONT, spoken()) for c in ("#FFFFFF", "#E07A00"))
    assert both.solve(noise) >= TARGET_CONTRAST and white.solve(noise) and both.alpha > white.alpha  # the weaker colour decides
    ground = both.under * both.alpha + 255 * (1 - both.alpha)
    assert contrast(luminance(both.colors[1]), luminance((ground,) * 3)) >= 4.5


def test_captions_follow_each_other_without_overlap(tmp_path):
    f = save(tmp_path / "w.json", [*spoken("第一句。第二句。", 0.5, 2), *spoken("第三句", 3, 4, "t")])
    parts = captions(Card(mode="karaoke", words=f, first=0, last=95), 24)
    assert [join(w.word for w in x) for _, x in parts] == ["第一句。", "第二句。", "第三句"]
    assert all(a.last < b.first for (a, _), (b, _) in zip(parts, parts[1:])) and parts[0][0].first == 12 and parts[-1][0].last <= 95
    assert len(captions(Card(mode="karaoke", words=f, first=72, last=95), 24)) == 1
    with pytest.raises(ValueError, match="no caption between"):
        captions(Card(mode="karaoke", words=f, first=110, last=120), 24)
    for bad in ({"mode": "karaoke"}, {"text": ""}, {"text": "x", "words": "w.json"}, {"mode": "karaoke", "words": "w.json", "motion": "rise"}):
        with pytest.raises(ValidationError):
            Card(first=0, last=20, **bad)


def test_srt_and_ass(tmp_path, capsys):
    w = Words(timing_source="manual", words=[
        *(Word(word=x, start_s=3599.5 + i / 2, end_s=3599.9996 + i / 2, segment_id="a") for i, x in enumerate(["光", "線 ", "{b}\\N"])),
        Word(word="End", start_s=3602, end_s=3603, segment_id="b")])
    f = tmp_path / "words.json"
    f.write_text(w.model_dump_json(), encoding="utf-8")
    assert cli.main(["subtitles", str(f), "--out", str(tmp_path / "o"), "--size", "720x1280"]) == 0 and capsys.readouterr().out.split() == ["words.srt", "words.ass"]
    blocks = (tmp_path / "o/words.srt").read_text(encoding="utf-8").strip().split("\n\n")
    assert blocks[0] == "1\n00:59:59,500 --> 01:00:01,250\n光線 {b}\\N" and blocks[1].startswith("2\n01:00:02,000 --> 01:00:03,250\nEnd")
    text = (tmp_path / "o/words.ass").read_text(encoding="utf-8")
    assert "PlayResX: 720" in text and "&H003DC8FF,&H00FFFFFF" in text and text.index("[Script Info]") < text.index("[V4+ Styles]") < text.index("[Events]")
    lines = [x for x in text.splitlines() if x.startswith("Dialogue: ")]
    assert lines[0] == "Dialogue: 0,0:59:59.50,1:00:01.25,Karaoke,,0,0,0,,{\\k50}光{\\k50}線 {\\k50}\\{b\\}\\\u2060N"
    style, form = (next(x for x in text.splitlines() if x.startswith(p)) for p in ("Style: ", "Format: Name, Font"))
    assert style.count(",") == form.count(",") and cli.main(["subtitles", str(tmp_path / "none.json")]) == 1


@needs_ffmpeg
def test_ffmpeg_reads_both_subtitle_files(tmp_path):
    subtitles.write(Words(timing_source="manual", words=spoken("光線穿過水面。It bends.", 0, 3)), tmp_path, "s")
    for ext in ("srt", "ass"):
        got = run([tool("ffmpeg"), "-v", "error", "-i", str(tmp_path / f"s.{ext}"), "-f", "srt", "-"]).stdout.decode("utf-8")
        assert got.count("-->") == 2 and "It bends." in re.sub("<.*?>", "", got)


@needs_ffmpeg
@needs_font
def test_assemble_with_voice_and_words(make_video, tmp_path, capsys):
    v = make_video(moving(48, W, H))
    t = tl([cut("a", 0, 47, v)], 48, audio=sound(tmp_path / "bed.wav", "0.2*sin(2*PI*220*t)", 2))
    (tmp_path / "t.json").write_text(t.model_dump_json(), encoding="utf-8")
    voice, words = sound(tmp_path / "v.wav", "0.2*sin(2*PI*900*t)", 1), save(tmp_path / "w.json", spoken())
    assert cli.main(["assemble", str(tmp_path / "t.json"), "--out", str(tmp_path / "f.mp4"), "--voice", str(voice), "--words", str(words)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["sound"]["ducked_db"] > 6 and r["cards"][0]["mode"] == "karaoke" and r["cards"][0]["text"] == "光線穿過水面 draws a net" and probe(tmp_path / "f.mp4")["frames"] == 48
    assert (tmp_path / "f.master.wav").is_file() and not (tmp_path / "f.master.mix.wav").exists()
    long = sound(tmp_path / "long.wav", "0.2*sin(2*PI*900*t)", 3)
    assert cli.main(["assemble", str(tmp_path / "t.json"), "--out", str(tmp_path / "g.mp4"), "--voice", str(long)]) == 1 and not (tmp_path / "g.mp4").exists()


# ---------- autopilot ----------
def seg(i, text="Light bends", **kw):
    return {"id": i, "text": text, "provider": "silent", **kw}


def test_files_without_a_voice_look_as_in_v1_1_0():
    d = json.loads(brief().model_dump_json())
    assert "voiceover" not in d and Brief.model_validate(d).voiceover is None
    card = json.loads(tl([cut("a", 0, 9)], 10, cards=[Card(text="x", first=0, last=9)]).model_dump_json())["cards"][0]
    assert set(card) == {"text", "first", "last", "position", "size", "color", "backing", "motion", "motion_frames"}
    full = brief(voiceover={"segments": [seg("a", shot_id="hook-a")]})
    assert Brief.model_validate_json(full.model_dump_json()) == full and "voiceover" in full.model_dump()
    again = Card(mode="karaoke", words="w.json", first=0, last=9)
    assert Card.model_validate_json(again.model_dump_json()) == again


def test_a_voice_changes_no_job_and_no_cache_key(tmp_path):
    plain, voiced = (Autopilot(b, tmp_path / str(i), ab=True) for i, b in enumerate((brief(), brief(voiceover={"segments": [seg("a", start_s=0, end_s=6)]}))))
    for p in (plain, voiced):
        p.timing = resolve_timing(p.b, "AB")
        p.frames = {s.id: s.frames for t in p.timing.values() for s in t.shots}
        p.route()
    assert plain.jobs == voiced.jobs and plain.twin == voiced.twin


def test_voiceover_timing_and_rules(tmp_path):
    v = {"segments": [seg("late", start_s=3, end_s=5.5), seg("a", shot_id="hook-a"), seg("b", shot_id="hook-b"), seg("two", shot_id="shot-02")]}
    t = resolve_timing(brief(voiceover=v), "AB")
    assert [x.id for x in t["A"].voice] == ["a", "two", "late"] and [x.id for x in t["B"].voice] == ["b", "two", "late"]
    assert (t["A"].voice[1].start_s, t["A"].voice[1].end_s) == (2, 3) and resolve_timing(brief(), "A")["A"].voice == ()
    for bad, why in (([seg("a", start_s=0, end_s=2.5), seg("b", shot_id="shot-02")], "overlap"), ([seg("a", start_s=5, end_s=7)], "ends at 7 s")):
        r = Autopilot(brief(voiceover={"segments": bad}), tmp_path).run()
        assert r["error_code"] == "TIMING_INVALID" and why in r["stages"][0]["detail"]
    with pytest.raises(ValidationError, match="unknown shots"):
        brief(voiceover={"segments": [seg("a", shot_id="nope")]})
    for bad in ({}, {"start_s": 1}, {"shot_id": "x", "start_s": 1, "end_s": 2}, {"start_s": 2, "end_s": 1}, {"shot_id": "x", "text": "…"}, {"shot_id": "x", "voice": "-rf"},
                {"shot_id": "x", "audio_path": "a.wav"}, {"shot_id": "x", "provider": "prerecorded"}):
        with pytest.raises(ValidationError):
            Voiceover(segments=[seg("a") | bad])


def test_a_missing_voice_stops_before_any_engine_runs(tmp_path):
    for provider, word in (("auto", "FRAMECRAFT_TTS_COMMAND"), ("kokoro", "FRAMECRAFT_KOKORO_PYTHON"), ("external", "no command")):
        r = Autopilot(brief(voiceover={"segments": [seg("a", shot_id="hook-a") | {"provider": provider}]}), tmp_path / provider).run()
        assert (r["error_code"], len(r["stages"])) == ("ENGINE_UNAVAILABLE", 1) and word in r["stages"][0]["detail"]


@needs_ffmpeg
def test_narration_that_is_too_long_is_never_cut(tmp_path):
    r = Autopilot(brief(voiceover={"segments": [seg("a", "這一句旁白對一秒的鏡頭來說實在是太長了", shot_id="shot-02")]}), tmp_path).run()
    assert (r["error_code"], len(r["stages"])) == ("AUDIO_LENGTH", 1) and "shorten the text" in r["stages"][0]["detail"]


@needs_ffmpeg
@needs_font
def test_two_films_with_their_own_voice(tmp_path, monkeypatch):
    """The whole pipeline with recordings and a stand-in for the recognizer."""
    buzz = "0.25*(sin(2*PI*180*t)+0.5*sin(2*PI*900*t))*(0.55-0.45*cos(2*PI*4*t))"
    files = {k: sound(tmp_path / f"{k}.wav", buzz, s) for k, s in (("a", 1.5), ("body", 2.6))}
    b = json.loads(brief().model_dump_json())
    for s in (*b["hooks"], *b["shots"]):
        s["card_position"] = "top"
    b["voiceover"] = {"align": "faster_whisper", "segments": [
        {"id": "a", "text": "Light bends.", "shot_id": "hook-a", "audio_path": {"path": str(files["a"]), "asset_id": "take-a"}}, seg("b", "光會轉彎。", shot_id="hook-b"),
        {"id": "body", "text": "Water draws 一張光的網。", "start_s": 3, "end_s": 6, "audio_path": str(files["body"])}]}
    monkeypatch.setattr(FasterWhisperAligner, "words", lambda self, script, audio, segment_id:
                        align_script_to_asr_words(script, [(script, 0.1, 1.2)], segment_id, 0, audio_seconds(audio)))
    out = tmp_path / "o"
    r = Autopilot(Brief.model_validate(b), out, ab=True).run()
    assert r["error_code"] == "RIGHTS_BLOCKED" and all(f"{x}: commercial use unknown" in r["stages"][-1]["detail"] for x in ("take-a", "voice-body"))
    films, sounds = r["stages"][7]["films"], r["stages"][6]["films"]
    for v in "AB":
        assert films[v]["fails"] == [] and films[v]["structure"]["contrast"]["karaoke_text"] >= 4.5 <= films[v]["structure"]["contrast"]["karaoke_highlight"]
        assert abs(audio_seconds(out / f"master_{v}.wav") - 6) <= 0.1 and abs(audio_seconds(out / f"voiceover_{v}.wav") - 6) < 0.01 and sounds[v]["ducked_db"] > 6
        assert abs(films[v]["technical"]["loudness"]["lufs"] + 14) <= 0.6 and films[v]["technical"]["loudness"]["true_peak"] <= -1.8
        assert (out / f"subtitles_{v}.srt").is_file() and (out / f"subtitles_{v}.ass").is_file()
    words = {v: json.loads((out / f"words_{v}.json").read_text(encoding="utf-8")) for v in "AB"}
    assert words["A"]["timing_source"] == "faster_whisper" and words["B"]["timing_source"] == "script_estimated"  # one silent segment makes the weaker claim
    assert join(w["word"] for w in words["A"]["words"]) == "Light bends. Water draws 一張光的網。" and words["B"]["words"][0]["word"] == "光"
    assert words["A"]["words"][2]["start_s"] == pytest.approx(3.1) and sha256_file(out / "voiceover_A.wav") != sha256_file(out / "voiceover_B.wav")
    record = {a["asset_id"]: a for a in json.loads((out / "provenance.json").read_text(encoding="utf-8"))["assets"]}
    assert record["take-a"]["sha256"] == sha256_file(files["a"]) and record["voice-b"]["origin"] == "synthesized"
    assert "take-a" in record["film-A"]["parents"] and "take-a" not in record["film-B"]["parents"]

    # times corrected by hand survive the next run, and declared rights open the gate
    words["A"] |= {"timing_source": "manual"}
    words["A"]["words"][0]["end_s"] = 0.33
    (out / "words_A.json").write_text(json.dumps(words["A"]), encoding="utf-8")
    b["assets"] = [{"asset_id": x, "commercial_use": "allowed"} for x in ("take-a", "voice-body")]
    pilot = Autopilot(Brief.model_validate(b), out)
    monkeypatch.setattr(PrerecordedAudioProvider, "speak", lambda *a: pytest.fail("a finished segment was made again"))
    assert pilot.run()["status"] == "HOLD" and json.loads((out / "words_A.json").read_text(encoding="utf-8"))["words"][0]["end_s"] == 0.33
    b["voiceover"]["segments"][0]["text"] = "Light turns."
    monkeypatch.undo()
    r = Autopilot(Brief.model_validate(b | {"voiceover": b["voiceover"] | {"align": "estimated"}}), out).run()
    assert "marked manual" in r["stages"][0]["detail"]


@needs_ffmpeg
def test_narration_goes_through_the_rules(tmp_path):
    pilot = Autopilot(brief(voiceover={"segments": [seg("a", "Guaranteed viral", shot_id="hook-a")], "captions": None}), tmp_path)
    tmp_path.mkdir(exist_ok=True)
    pilot.resolve()
    pilot.route()
    pilot.storyboard()
    r = pilot.rules()
    assert r["status"] == "FAIL" and "narration a: UNVERIFIED_REACH" in r["detail"]


@needs_ffmpeg
def test_auto_falls_back_to_an_estimate_and_says_why(tmp_path, monkeypatch):
    monkeypatch.setattr(FasterWhisperAligner, "installed", staticmethod(lambda: True))
    monkeypatch.setattr(asr.FasterWhisperAligner, "words", lambda *a: (_ for _ in ()).throw(OSError("no network")))
    wav = sound(tmp_path / "a.wav", "0.2*sin(2*PI*300*t)", 1)
    for mode in ("auto", "faster_whisper"):
        b = brief(voiceover={"align": mode, "segments": [{"id": "a", "text": "Hi", "shot_id": "hook-a", "audio_path": str(wav)}]})
        row = Autopilot(b, tmp_path / mode).resolve() if (tmp_path / mode).mkdir() is None else {}
        if mode == "auto":
            assert row["voice"]["a"]["timing_source"] == "script_estimated" and "no network" in row["voice"]["a"]["note"]
        else:
            assert row["error_code"] == "ENGINE_UNAVAILABLE" and "no network" in row["detail"]


@needs_ffmpeg
def test_silent_stub_is_deterministic(tmp_path):
    a, b = (SilentStubTTSProvider().speak("Hello 世界", tmp_path / f"{x}.wav") for x in "ab")
    assert a.read_bytes() == b.read_bytes() and audio_seconds(a) > 0.5
