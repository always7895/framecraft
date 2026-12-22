import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError

from framecraft.media import contrast, decode, luminance, probe, sha256_file
from framecraft.post.master_assembler import TARGET_CONTRAST, Card, CardLayer, Cut, Timeline, assemble, find_font, wrap

W, H = 360, 640
try:
    FONT = find_font()
except FileNotFoundError:
    FONT = None
needs_font = pytest.mark.skipif(FONT is None, reason="no CJK font installed")


def tl(cuts, total, **kw):
    return Timeline(**{"width": W, "height": H, "total_frames": total, "cuts": cuts, **kw})


def cut(i, a, b, src="x.mp4", **kw):
    return Cut(id=i, first=a, last=b, source=src, **kw)


@pytest.mark.parametrize("cuts, total", [
    ([("a", 0, 9), ("b", 11, 19)], 20), ([("a", 0, 9), ("b", 9, 19)], 20), ([("a", 0, 9)], 11), ([("a", 1, 9)], 10), ([("a", 0, 9), ("b", 10, 8)], 9)])
def test_frame_conservation(cuts, total):
    with pytest.raises(ValidationError, match="expected to start|timeline declares"):
        tl([cut(*c) for c in cuts], total)


def test_cards_must_fit_the_timeline():
    for cards in ([Card(text="x", first=0, last=10)], [Card(text="x", first=0, last=5), Card(text="y", first=5, last=9)]):
        with pytest.raises(ValidationError):
            tl([cut("a", 0, 9)], 10, cards=cards)


@needs_ffmpeg
def test_source_checks(make_video):
    v = make_video(moving(20, W, H))
    assert tl([cut("a", 0, 9, v, sha256=sha256_file(v)), cut("b", 10, 19, v, trim=10)], 20).source_errors() == []
    text = " ".join(tl([cut("a", 0, 9, v, trim=11), cut("b", 10, 19, v, trim=5, sha256="0" * 64), cut("c", 20, 21, "none.mp4")], 22, fps=25).source_errors())
    for part in ("needs source frames 11..20", "replays frames of a", "hash mismatch", "missing none.mp4", "source runs at 24/1"):
        assert part in text


@needs_ffmpeg
def test_assembly_order_length_and_audio(make_video, tmp_path):
    a, b = make_video(moving(12, W, H)), make_video([np.full((H, W, 3), 128, np.uint8)] * 8)
    short_audio = make_video(moving(3, W, H), audio="sine=frequency=300")
    out = tmp_path / "母帶.mp4"
    r = assemble(tl([cut("a", 0, 9, a, trim=2), cut("b", 10, 14, b)], 15, audio=short_audio), out)
    info = probe(out)
    assert r["frames"] == info["frames"] == 15 and info["channels"] and r["sha256"] == sha256_file(out)
    got, src = list(decode(out, W, H)), list(decode(a, W, H))
    errors = [np.abs(got[0].astype(int) - f).mean() for f in src]
    assert int(np.argmin(errors)) == 2
    assert abs(got[9].astype(int) - src[11]).mean() < 6 and abs(got[10].mean() - 128) < 3


@needs_font
@pytest.mark.parametrize("color, bg", [("#FFFFFF", 255), ("#FFFFFF", 120), ("#1A1C1E", 0), ("#F2C14E", 230), ("#FFFFFF", 0)])
def test_backing_reaches_contrast_and_is_minimal(color, bg):
    card = Card(text="雲端影像 STUDIO", first=0, last=0, color=color)
    layer = CardLayer(card, tl([cut("a", 0, 0)], 1), FONT)
    frame = np.full((H, W, 3), bg, np.uint8)
    assert layer.solve([frame]) >= TARGET_CONTRAST
    assert layer.alpha == 0 or layer.worst(frame, layer.alpha - 0.05) < TARGET_CONTRAST
    layer.draw(frame)
    x0, y0, x1, y1 = layer.lines[0]
    region, ink = frame[y0:y1, x0:x1, ::-1], layer.text[y0:y1, x0:x1]
    assert contrast(luminance(layer.color), luminance(region[ink == 0])).min() >= 4.5


@needs_font
def test_contrast_is_local_and_per_line():
    """A small bright patch under one character fails even though the average contrast is high."""
    card = Card(text="第一行文字\n第二行文字", first=0, last=0)
    layer = CardLayer(card, tl([cut("a", 0, 0)], 1), FONT)
    assert len(layer.lines) == 2
    frame = np.zeros((H, W, 3), np.uint8)
    assert layer.worst(frame, 0) > 20
    x0, y0, x1, y1 = layer.lines[1]
    frame[y0:y1, x1 - 20:x1] = 255
    assert layer.worst(frame, 0) < 1.1
    assert layer.solve([np.zeros_like(frame), frame]) >= 4.5 and layer.alpha > 0  # the worst frame decides


@needs_font
def test_card_stays_in_the_safe_area_or_is_refused():
    t = tl([cut("a", 0, 0)], 1)
    for pos in ("top", "center", "bottom"):
        layer = CardLayer(Card(text="安全區內的一段比較長的說明文字 safe area", first=0, last=0, position=pos), t, FONT)
        x0, y0, x1, y1 = layer.box
        assert len(layer.lines) > 1
        assert all(a >= x0 and b >= y0 and c <= x1 and d <= y1 for a, b, c, d in layer.lines)
    with pytest.raises(ValueError, match="safe area"):
        CardLayer(Card(text="W" * 60, first=0, last=0, size=0.2), t, FONT)
    with pytest.raises(ValueError, match="no glyph"):
        CardLayer(Card(text="\U0001f9ff", first=0, last=0), t, FONT)
    with pytest.raises(ValueError, match="cannot reach"):
        CardLayer(Card(text="灰", first=0, last=0, color="#767676"), t, FONT).solve([np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)] )


def test_wrap_keeps_every_character():
    class Mono:
        getlength = staticmethod(len)

    text = "雲端影像工作室 frame craft studio 測試"
    lines = wrap(text, Mono, 8)
    assert all(len(x) <= 8 for x in lines) and "".join(lines).replace(" ", "") == text.replace(" ", "")


@needs_ffmpeg
@needs_font
def test_card_survives_encoding(make_video, tmp_path):
    """Measure contrast again on the encoded master, on the real picture."""
    bright = [np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(10, W, H)]
    v, out = make_video(bright), tmp_path / "m.mp4"
    t = tl([cut("a", 0, 9, v)], 10, cards=[Card(text="雲端影像工作室", first=2, last=7)])
    r = assemble(t, out, FONT)
    assert r["cards"][0]["contrast"] >= 4.5 and r["cards"][0]["backing"] > 0
    layer = CardLayer(t.cards[0], t, FONT)
    got, src = list(decode(out, W, H)), list(decode(v, W, H))
    x0, y0, x1, y1 = layer.lines[0]
    far = layer.text[y0:y1, x0:x1] == 0
    far &= ~(np.lib.stride_tricks.sliding_window_view(np.pad(layer.text[y0:y1, x0:x1] > 0, 3), (7, 7)).any(axis=(2, 3)))
    for i in range(2, 8):
        assert np.percentile(contrast(1.0, luminance(got[i][y0:y1, x0:x1, ::-1][far])), 5) >= 4.5
    assert np.abs(got[1].astype(int) - src[1]).mean() < 4 and np.abs(got[8].astype(int) - src[8]).mean() < 4
