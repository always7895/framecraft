import wave

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg

from framecraft import media
from framecraft.media import AudioDurationMismatchError, Encoder, audio_seconds, conform, decode, find_tool, probe, run, tool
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
