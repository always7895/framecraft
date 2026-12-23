"""Picture, sound and words of trim-silence come from one list of kept frames."""
import json
import wave
from fractions import Fraction

import numpy as np
import pytest
from conftest import needs_ffmpeg

from framecraft import cli
from framecraft.audio.words import Word, Words
from framecraft.clip.silence import RATE, keep, retime, silences, trim
from framecraft.media import Encoder, audio_seconds, decode, probe
from framecraft.post.master_assembler import Timeline, assemble

W, H, F24 = 64, 48, Fraction(24)
TONES = [(0.5, 1.5, 300), (3.0, 4.0, 600), (6.2, 7.4, 900)]  # start, end, Hz: what is "said"; the rest is silence


def spoken(*items):
    return Words(timing_source="manual", words=tuple(Word(word=w, start_s=a, end_s=b, segment_id="s", line_idx=i) for i, (w, a, b) in enumerate(items)))


WORDS = spoken(("Hello, ", 0.55, 1.05), ("你", 1.05, 1.45), ("好。", 3.02, 3.98), ("End.", 6.3, 7.3))


def gray(i):
    """The number of a frame as two brightness levels, which survive the encoder."""
    return np.concatenate([np.full((H, W // 2, 3), 20 + 13 * v, np.uint8) for v in divmod(i, 16)], axis=1)


def number(frame):
    a, b = (round((frame[8:-8, s].mean() - 20) / 13) for s in (slice(6, W // 2 - 6), slice(W // 2 + 6, W - 6)))
    return a * 16 + b


def write(path, x):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, RATE, 0, "NONE", ""))
        f.writeframes((x * 32767).astype("<i2").tobytes())
    return path


def tones(seconds):
    t = np.arange(round(seconds * RATE)) / RATE
    return sum(0.4 * np.sin(2 * np.pi * hz * t) * ((t >= a) & (t < b)) for a, b, hz in TONES) + 0.0005 * np.sin(2 * np.pi * 50 * t)


@pytest.fixture(scope="module")
def talk(tmp_path_factory):
    """8 s at 24 and at 29.97 frames per second, every frame numbered."""
    d, out = tmp_path_factory.mktemp("訪談"), {}
    for fps in (F24, Fraction(30000, 1001)):
        n = round(8 * fps)
        wav = write(d / f"{n}.wav", tones(n / fps))
        with Encoder(d / f"talk {n}.mp4", W, H, fps, audio=wav, frames=n) as e:
            for i in range(n):
                e.write(gray(i).tobytes())
        out[fps] = d / f"talk {n}.mp4"
    return out


def pitch(x):
    return np.abs(np.fft.rfft(x * np.hanning(len(x)))).argmax() * RATE / len(x)


def test_silences_and_kept_frames(tmp_path):
    wav = write(tmp_path / "a.wav", tones(8))
    quiet = silences(wav, -40, 0.5)
    assert np.allclose(quiet, [(0, 0.5), (1.5, 3), (4, 6.2), (7.4, 8)], atol=0.011)
    assert silences(wav, -40, 1.6) == quiet[2:3] and silences(wav, -90, 0.5) == []
    runs, spared = keep(quiet, 192, F24, 0.1)
    assert spared == 0 and [r.at for r in runs] == [0, runs[0].count, runs[0].count + runs[1].count]
    for r, (a, b, _) in zip(runs, TONES, strict=True):  # nothing that sounds is cut, and never more than the padding and one frame is left
        assert a - 0.1 - 1 / 24 - 0.011 <= r.first / 24 <= a and b <= (r.first + r.count) / 24 <= b + 0.1 + 1 / 24 + 0.011
    assert keep([], 192, F24, 0.1)[0] == [(0, 192, 0)]
    with pytest.raises(ValueError, match="everything is below"):
        keep([(0, 8)], 192, F24, 0.1)


def test_a_word_is_never_cut_and_keeps_text_length_and_caption():
    quiet = [(1.0, 5.0)]
    words = spoken(("before ", 0.2, 0.9), ("whisper", 2.5, 3.0), ("after", 5.1, 5.6))
    runs, spared = keep(quiet, 144, F24, 0.1, words.words)
    assert spared == 12 and [(r.first, r.count) for r in runs] == [(0, 27), (60, 12), (117, 27)]
    new = retime(words, runs, F24)
    assert [(w.word, w.segment_id, w.line_idx) for w in new.words] == [(w.word, w.segment_id, w.line_idx) for w in words.words] and new.timing_source == "manual"
    for r, old, w in zip(runs, words.words, new.words):
        assert w.start_s - r.at / 24 == pytest.approx(old.start_s - r.first / 24, abs=2e-6) and w.end_s - w.start_s == pytest.approx(old.end_s - old.start_s, abs=2e-6)


@needs_ffmpeg
@pytest.mark.parametrize("fps", [F24, Fraction(30000, 1001)], ids=["24", "29.97"])
def test_picture_sound_and_words_share_every_cut(talk, tmp_path, fps):
    out = tmp_path / "out"
    r = trim(talk[fps], out, words=WORDS)
    kept = [i for k in r["kept"] for i in range(k["first"], k["last"] + 1)]
    assert len(r["kept"]) == 3 and r["frames"] == len(kept) == probe(out / "film.mp4")["frames"]
    assert r["removed_s"] == pytest.approx(float((r["frames_before"] - len(kept)) / fps), abs=1e-3)
    assert [number(f) for f in decode(out / "film.mp4", W, H)] == kept  # frame by frame
    assert abs(audio_seconds(out / "film.mp4") - len(kept) / fps) <= 0.1 and abs(r["sound_minus_picture_s"]) <= 0.1
    with wave.open(str(out / "audio.wav")) as f:
        assert f.getnframes() == round(len(kept) / fps * RATE)
        x = np.frombuffer(f.readframes(f.getnframes()), "<i2") / 32768
    for a, b, hz in TONES:  # the sound of every kept part begins where its frame does
        k = next(k for k in r["kept"] if k["first"] / fps <= a and b <= (k["last"] + 1) / fps)
        by = float((k["at"] - k["first"]) / fps)
        on = np.flatnonzero(np.abs(x[round((k["at"]) / fps * RATE):]) > 0.05)[0] + round(k["at"] / fps * RATE)
        assert abs(on / RATE - (a + by)) < 0.003 and abs(pitch(x[round((a + by + 0.1) * RATE):round((b + by - 0.1) * RATE)]) - hz) < 3
    new = Words.model_validate_json((out / "words.json").read_bytes())
    assert "".join(w.word for w in new.words) == "".join(w.word for w in WORDS.words)
    for old, w in zip(WORDS.words, new.words, strict=True):  # the frame on screen when a word starts is the same as before
        then = [int((s + 1e-6) * fps) for s in (old.start_s, w.start_s)]
        assert kept[then[1]] == then[0] and w.end_s - w.start_s == pytest.approx(old.end_s - old.start_s, abs=2e-6)
    assert (out / "timeline.json").exists() == (fps == F24) and bool(r["notes"]) == (fps != F24)
    if fps == F24:
        tl = Timeline.model_validate_json((out / "timeline.json").read_bytes())
        assert tl.source_errors() == [] and tl.total_frames == len(kept)
        assemble(tl, tmp_path / "again.mp4")
        assert [number(f) for f in decode(tmp_path / "again.mp4", W, H)] == kept


@needs_ffmpeg
def test_cli_and_refusals(talk, tmp_path, capsys):
    film, words, out = str(talk[F24]), tmp_path / "words.json", tmp_path / "out"
    words.write_text(WORDS.model_dump_json(), encoding="utf-8")
    assert cli.main(["trim-silence", film, "--out", str(out), "--words", str(words), "--min-silence", "2"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert len(r["kept"]) == 2 and set(r["files"]) == {"film.mp4", "audio.wav", "words.json", "timeline.json"} and str(tmp_path) not in json.dumps(r)
    assert sorted(p.name for p in out.iterdir()) == sorted([*r["files"], "trim_report.json"])
    late = tmp_path / "late.json"
    late.write_text(spoken(("x", 60, 61)).model_dump_json(), encoding="utf-8")
    for args, why in (([film, "--out", str(out)], "words.json of another run"), ([film, "--out", str(tmp_path), "--words", str(words)], "would replace words.json"),
                      ([str(out / "film.mp4"), "--out", str(out), "--words", str(late)], "would replace the film"),
                      ([film, "--out", str(tmp_path / "b"), "--words", str(late)], "another film"),
                      ([film, "--out", str(tmp_path / "b"), "--threshold-db", "3"], "threshold_db"),
                      ([film, "--out", str(tmp_path / "b"), "--threshold-db", "-1"], "everything is below")):
        assert cli.main(["trim-silence", *args]) == 1 and why in capsys.readouterr().err
