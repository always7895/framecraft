import hashlib
import os
import time
import wave

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg

from framecraft import media
from framecraft.media import AudioDurationMismatchError, Encoder, audio_seconds, conform, decode, find_tool, missing_colors, probe, run, tool
from framecraft.post import master_assembler
from framecraft.post.master_assembler import Card, CardLayer, Cut, Timeline, load_font

W, H = 180, 320


def tone(path, seconds):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes((np.sin(np.arange(round(seconds * 48000)) / 20) * 8000).astype("<i2").repeat(2).tobytes())
    return path


# ---------- probe without ffprobe ----------
@needs_ffmpeg
@pytest.mark.skipif(not find_tool("ffprobe"), reason="nothing to compare with")
@pytest.mark.parametrize("args", [
    ["-r", "24", "-pix_fmt", "yuv420p"], ["-r", "30000/1001", "-pix_fmt", "yuv420p"], ["-r", "24000/1001", "-pix_fmt", "yuv444p"], ["-r", "12.5", "-pix_fmt", "yuv420p"]])
@pytest.mark.parametrize("sound", [[], ["-ac", "1", "-ar", "44100"], ["-ac", "2", "-ar", "48000"], ["-ac", "6", "-ar", "48000"]])
def test_probe_gives_the_same_facts_with_ffmpeg_alone(args, sound, tmp_path, monkeypatch):
    out = tmp_path / "影片 Video: 16x16, 99 fps.mp4".replace(":", "")
    run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=128x96:d=1:r=60", *(["-f", "lavfi", "-i", "sine=d=1"] if sound else []),
         *args, "-c:v", "libx264", *(["-c:a", "aac", *sound] if sound else []), "-metadata", "title=Stream #0:0: Video: fake, 1x1, 5 fps", str(out)])
    want = probe(out)
    monkeypatch.setattr(media, "find_tool", lambda name, real=find_tool: None if name == "ffprobe" else real(name))
    assert probe(out) == want


@needs_ffmpeg
def test_probe_without_ffprobe_refuses_a_file_without_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(media, "find_tool", lambda name, real=find_tool: None if name == "ffprobe" else real(name))
    with pytest.raises(ValueError, match="no video stream"):
        probe(tone(tmp_path / "a.wav", 0.5))


def test_ffmpeg_of_the_extra_is_the_last_resort(monkeypatch):
    extra = pytest.importorskip("imageio_ffmpeg")
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    monkeypatch.delenv("FRAMECRAFT_FFMPEG", raising=False)
    monkeypatch.delenv("FRAMECRAFT_FFPROBE", raising=False)
    assert find_tool("ffmpeg") == extra.get_ffmpeg_exe() and find_tool("ffprobe") is None
    monkeypatch.setattr(extra, "get_ffmpeg_exe", lambda: (_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(FileNotFoundError, match=r"framecraft-studio\[ffmpeg\]"):
        tool("ffmpeg")


# ---------- sound length ----------
@needs_ffmpeg
@pytest.mark.parametrize("seconds, good", [(1.0, True), (1.08, True), (0.92, True), (1.2, False), (0.8, False), (3.0, False)])
def test_narration_is_never_cut_or_padded_in_silence(seconds, good, tmp_path):
    wav, out, frames = tone(tmp_path / "a.wav", seconds), tmp_path / "f.mp4", moving(24, W, H)
    assert audio_seconds(wav) == pytest.approx(seconds, abs=0.002)

    def encode(**kw):
        with Encoder(out, W, H, 24, audio=wav, frames=24, **kw) as e:
            for f in frames:
                e.write(f.tobytes())

    if good:
        encode()
    else:
        with pytest.raises(AudioDurationMismatchError):
            encode()
        assert list(tmp_path.glob("f.mp4*")) == []
        encode(loop_audio=True)
    assert probe(out)["frames"] == 24 and audio_seconds(out) == pytest.approx(1, abs=0.05)


# ---------- clips from outside ----------
@needs_ffmpeg
@pytest.mark.parametrize("rate, count, in_s", [(24, 24, 0), (30, 40, 0.2), (16, 17, 0), (60, 90, 0.5), (25, 25, 0)])
def test_conform_gives_size_rate_and_length_without_repeated_frames(rate, count, in_s, make_video, tmp_path):
    out = tmp_path / "fit.mp4"
    conform(make_video(moving(count, 320, 320), fps=rate, audio="sine"), out, W, H, 24, 24, in_s)
    got = probe(out)
    assert (got["width"], got["height"], got["fps"], got["cfr"], got["frames"], got["channels"], got["pix_fmt"]) == (W, H, "24/1", True, 24, 0, "yuv420p")
    g = [f.astype(int) for f in decode(out, W, H, gray=True)]
    assert min(np.abs(a - b).mean() for a, b in zip(g, g[1:])) > 1


@needs_ffmpeg
def test_conform_refuses_a_short_clip(make_video, tmp_path):
    with pytest.raises(ValueError, match="the shot needs 24"):
        conform(make_video(moving(12, W, H)), tmp_path / "fit.mp4", W, H, 24, 24)
    assert not (tmp_path / "fit.mp4").exists()


@needs_ffmpeg
def test_conform_labels_an_hd_clip_without_colour_facts_as_bt709(tmp_path):
    def source(name, size, matrix="unknown", primaries="unknown", trc="unknown"):
        run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", f"color=c=0x20C040:s={size}:r=24:d=0.5", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
             f"setparams=colorspace={matrix}:color_primaries={primaries}:color_trc={trc}", "-c:v", "libx264", str(tmp_path / name)])
        return tmp_path / name

    everything = {"colorspace": "bt709", "color_primaries": "bt709", "color_trc": "bt709"}
    hd = source("hd.mp4", "1280x720")
    assert missing_colors(hd) == missing_colors(source("tall.mp4", "720x1280")) == everything
    assert missing_colors(source("sd.mp4", "640x360")) == {}
    assert missing_colors(source("named.mp4", "1280x720", "bt709", "bt709", "bt709")) == {}
    assert missing_colors(source("bt601.mp4", "1280x720", "smpte170m")) == {}  # it says so, so nothing is assumed
    assert missing_colors(source("half.mp4", "1280x720", primaries="bt2020")) == {"colorspace": "bt709", "color_trc": "bt709"}

    def colour(video):
        return next(iter(decode(video, 320, 180)))[90, 160].astype(int)

    assert conform(hd, tmp_path / "fit.mp4", 1280, 720, 24, 12) == everything and missing_colors(tmp_path / "fit.mp4") == {}
    want = np.array([0x40, 0xC0, 0x20])
    assert np.abs(colour(tmp_path / "fit.mp4") - want).max() <= 5 < 15 < np.abs(colour(hd) - want).max()  # read as BT.601 the green is off


# ---------- seek ----------
GOP = ["-c:v", "libx264", "-bf", "3", "-g", "48", "-pix_fmt", "yuv420p"]


@needs_ffmpeg
@pytest.mark.parametrize("name, encode, remux", [
    ("b_frames.mp4", GOP, None), ("no_b_frames.mp4", ["-c:v", "libx264", "-bf", "0", "-g", "24"], None), ("starts_at_5s.mp4", GOP, ["-output_ts_offset", "5"]),
    ("starts_at_5s.mkv", GOP, ["-output_ts_offset", "5.013"]), ("edit_list.mp4", GOP, ["-ss", "1.3"]),
    ("ntsc.mov", [*GOP, "-r", "30000/1001"], None), ("changing_rate.mkv", [*GOP, "-vf", "select='not(eq(mod(n,7),3))'", "-fps_mode", "vfr"], None),
    ("hevc.mp4", ["-c:v", "libx265", "-x265-params", "log-level=none:keyint=48:open-gop=0"], None)])
def test_seek_gives_exactly_the_frames_of_trim(name, encode, remux, tmp_path, monkeypatch):
    out = tmp_path / f"影 {name}"
    first = tmp_path / f"first{out.suffix}" if remux else out
    run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=6", *encode, str(first)])
    if remux:
        run([tool("ffmpeg"), "-v", "error", "-y", *(remux if remux[0] == "-ss" else []), "-i", str(first), "-c", "copy", *(remux if remux[0] != "-ss" else []), str(out)])

    def hashes(**kw):
        return [hashlib.sha256(f.tobytes()).hexdigest() for f in decode(out, 160, 90, **kw)]

    everything = hashes()
    n = len(everything)
    assert n > 90 and len(set(everything)) == n
    for start in (1, 2, 47, 48, 49, 50, n - 13, n - 1):
        assert media._seek(out, start), "this file has to take the fast way"
        assert hashes(start=start, count=9) == everything[start:start + 9], start
    assert hashes(start=n - 30) == everything[-30:]  # to the end of the tail
    assert hashes(start=n, count=3) == [] and media._seek(out, 0) == []
    monkeypatch.setattr(media, "_seek", lambda *a: [])
    assert hashes(start=50, count=9) == everything[50:59]


@needs_ffmpeg
def test_seek_is_left_out_where_the_file_cannot_promise_the_frame(tmp_path):
    for name, codec in (("a.ts", GOP), ("a.mkv", ["-c:v", "libvpx", "-auto-alt-ref", "1", "-b:v", "200k"])):
        run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=2", *codec, str(tmp_path / name)])
        assert media._seek(tmp_path / name, 20) == []
        assert len(list(decode(tmp_path / name, 160, 90, start=20, count=5))) == 5
    for name, codec in (("hevc.mp4", ["-c:v", "libx265", "-x265-params", "log-level=none:keyint=48:open-gop=1"]), ("h264.mp4", [*GOP, "-x264-params", "open-gop=1"])):
        # an open group: frame 47 is shown before key frame 48 and needs the group before it
        clip = tmp_path / name
        run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=160x90:r=24:d=6", *codec, str(clip)])
        want = [f.tobytes() for f in decode(clip, 160, 90)][47:50]
        assert media._seek(clip, 47) == [] and [f.tobytes() for f in decode(clip, 160, 90, start=47, count=3)] == want
    clip = tmp_path / "again.mp4"
    for seconds, start in ((1, 30), (2, 30)):  # another film under the same name is measured again
        run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s=160x90:r=24:d={seconds}", *GOP, str(clip)])
        assert bool(media._seek(clip, start)) == (seconds == 2)


# ---------- encoder ----------
@needs_ffmpeg
def test_write_stops_when_ffmpeg_is_dead(tmp_path):
    out, sent = tmp_path / "f.mp4", 0
    frame = np.zeros((H, W, 3), np.uint8).tobytes()
    with pytest.raises(RuntimeError, match="ffmpeg encode failed"):
        with Encoder(out, W, H, 24) as e:
            for sent in range(10_000):  # noqa: B007
                if sent == 5:
                    e._p.kill()
                    e._p.wait()
                e.write(frame)
    assert sent == 5 and os.listdir(tmp_path) == []


@needs_ffmpeg
def test_write_passes_on_what_ffmpeg_said(tmp_path):
    with pytest.raises(RuntimeError, match="(?i)invalid|error|no such"):
        with Encoder(tmp_path / "f.unknown", W, H, 24) as e:
            for _ in range(500):
                e.write(bytes(W * H * 3))
                time.sleep(0.01)
            pytest.fail("500 frames went to a dead process")


# ---------- fonts ----------
def test_latin_text_needs_no_cjk_font(monkeypatch):
    monkeypatch.setattr(master_assembler, "FONTS", ())
    monkeypatch.delenv("FRAMECRAFT_FONT", raising=False)
    t = Timeline(width=360, height=640, total_frames=1, cuts=[Cut(id="a", first=0, last=0, source="x.mp4")])
    layer = CardLayer(Card(text="How light moves: 50% \u201cbent\u201d", first=0, last=0), t)
    assert layer.text.max() == 1 and layer.solve([np.full((640, 360, 3), 128, np.uint8)]) >= 5
    with pytest.raises(ValueError, match="no glyph"):  # the built-in font is small; a missing letter is an error, never a box
        CardLayer(Card(text="caf\u00e9", first=0, last=0), t)
    for text in ("光", "かな", "한글", "Latin 和中文", "\uff21"):
        with pytest.raises(FileNotFoundError, match="FRAMECRAFT_FONT"):
            load_font(text, 20)
