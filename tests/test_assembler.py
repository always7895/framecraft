import weakref

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError

from framecraft.media import AudioDurationMismatchError, contrast, decode, luminance, probe, sha256_file
from framecraft.post.master_assembler import TARGET_CONTRAST, Card, CardLayer, Cut, Timeline, assemble, find_font, wrap
from framecraft.qa.structure_gate import text_contrast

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
    t = tl([cut("a", 0, 9, a, trim=2), cut("b", 10, 14, b)], 15, audio=short_audio)
    with pytest.raises(AudioDurationMismatchError, match="lasts 0.1. s, the picture 0.62 s"):
        assemble(t, out)
    assert not out.exists()
    r = assemble(t.model_copy(update={"audio_loop": True}), out)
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


STYLES = ("edge_band", "clean_shadow", "box")


@needs_font
@pytest.mark.parametrize("position", ["top", "center", "bottom"])
def test_edge_band_is_a_smooth_gradient_to_the_frame_edge(position):
    layer = CardLayer(Card(text="雲端影像", first=0, last=0, position=position, backing="edge_band"), tl([cut("a", 0, 0)], 1), FONT)
    column = layer.backing[:, 0]
    assert (layer.backing == column[:, None]).all()  # full width, so there is no box
    assert np.abs(np.diff(column)).max() < 0.05 and column.min() == 0
    _, y0, _, y1 = layer.lines[0]
    assert (column[y0 - layer.rim:y1 + layer.rim] == 1).all()
    assert (column[0], column[-1]) == {"top": (1, 0), "center": (0, 0), "bottom": (0, 1)}[position]


@needs_font
def test_clean_shadow_follows_the_letters():
    shadow, box = (CardLayer(Card(text="I          I", first=0, last=0, backing=b), tl([cut("a", 0, 0)], 1), FONT) for b in ("clean_shadow", "box"))
    x0, y0, x1, y1 = shadow.lines[0]
    at = ((y0 + y1) // 2, (x0 + x1) // 2)
    assert shadow.backing[at] < 0.05 and box.backing[at] == 1 and (shadow.backing[shadow.zone] == 1).all()


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("color", ["#FFFFFF", "#F2C14E", "#1A1C1E"])
def test_three_layers_keep_wcag_after_yuv420p(style, color, make_video, tmp_path):
    """The encoder and the platform font cost contrast, so the finished H.264 file is measured, not the drawing."""
    shade = 60 if color != "#1A1C1E" else -40
    v = make_video([np.clip(f.astype(int) + shade, 0, 255).astype(np.uint8) for f in moving(16, W, H)])
    cards = [Card(text="雲端 STUDIO", first=0, last=15, position=p, backing=style, color=color, motion="rise", motion_frames=6) for p in ("top", "center", "bottom")]
    t, out = tl([cut("a", 0, 15, v)], 16, cards=cards), tmp_path / "m.mp4"
    assert all(c["contrast"] >= TARGET_CONTRAST for c in assemble(t, out, FONT)["cards"])
    assert probe(out)["pix_fmt"] == "yuv420p"
    got = text_contrast(out, t, FONT)
    assert min(got.values()) >= 4.5, got


@needs_ffmpeg
@needs_font
def test_small_bright_spots_do_not_split_solver_and_gate(make_video, tmp_path):
    """Regression: the solver once measured pixels under the letters too, so a small light passed there and failed on the film."""
    film = []
    for i in range(12):
        f = np.full((H, W, 3), 12, np.uint8)
        for k in range(9):
            f[470 + 8 * (k % 3):474 + 8 * (k % 3), 60 + 28 * k + i:64 + 28 * k + i] = 250
        film.append(f)
    t, out = tl([cut("a", 0, 11, make_video(film))], 12, cards=[Card(text="光點經過文字", first=0, last=11, backing="edge_band")]), tmp_path / "m.mp4"
    assemble(t, out, FONT)
    assert text_contrast(out, t, FONT)["bottom"] >= 4.5


@needs_font
def test_rise_moves_then_settles():
    card = Card(text="上升", first=0, last=20, motion="rise", motion_frames=8, backing="edge_band")
    layer = CardLayer(card, tl([cut("a", 0, 20)], 21), FONT)

    def drawn(i):
        f = np.zeros((H, W, 3), np.uint8)
        layer.draw(f, i)
        return f

    def middle(f):
        y = np.nonzero(f.max(axis=(1, 2)) > 20)[0]
        return y.mean()

    frames = [drawn(i) for i in range(12)]
    assert middle(frames[1]) > middle(frames[4]) > middle(frames[8]) and frames[1].max() < frames[8].max() == 255
    assert (frames[8] == frames[11]).all() and (frames[8] == drawn(None)).all()
    with pytest.raises(ValidationError, match="before its motion"):
        tl([cut("a", 0, 9)], 10, cards=[Card(text="x", first=0, last=5, motion="rise")])


@needs_ffmpeg
@pytest.mark.parametrize("enter", ["punch", "dip"])
def test_transitions_change_own_frames_only(enter, make_video, tmp_path):
    a, b = make_video(moving(12, W, H)), make_video(moving(12, W, H, start=30))
    films = []
    for i, kind in enumerate(("cut", enter)):
        assemble(tl([cut("a", 0, 9, a), cut("b", 10, 19, b, enter=kind)], 20), tmp_path / f"{i}.mp4")
        films.append(list(decode(tmp_path / f"{i}.mp4", W, H)))
    gap = [np.abs(x.astype(int) - y).mean() for x, y in zip(*films)]
    assert len(films[1]) == 20 and max(gap[:10]) < 3 and gap[10] > 8 and gap[10] > gap[13] and max(gap[17:]) < 3


def solve_from_a_list(layer, frames):
    """The solver of v1.3.0, which kept every frame of a card in memory."""
    kept, step = list(frames), 0
    for f in kept:
        while layer.worst(f, step * 0.05) < TARGET_CONTRAST:
            step += 1
    return step * 0.05, min(layer.worst(f, step * 0.05) for f in kept)


@needs_font
@pytest.mark.parametrize("backing", STYLES)
def test_streaming_solver_gives_the_contrast_of_the_old_one_without_keeping_the_frames(backing):
    n, alive, most = 60, 0, 0

    class Frame(np.ndarray):  # a plain array takes no weak reference
        pass

    def gone():
        nonlocal alive
        alive -= 1

    def film():  # gets brighter, then darker, so the worst frame is in the middle
        nonlocal alive, most
        for i in range(n):
            f = np.clip(np.random.default_rng(i).integers(0, 120, (H, W, 3)) + 130 * np.sin(np.pi * i / n), 0, 255).astype(np.uint8).view(Frame)
            weakref.finalize(f, gone)
            alive += 1
            most = max(most, alive)
            yield f

    t = tl([cut("a", 0, n - 1)], n)
    new, old = (CardLayer(Card(text="串流求解 STREAM", first=0, last=n - 1, backing=backing), t, FONT) for _ in range(2))
    got = new.solve(film)
    assert most <= 3, f"{most} of {n} frames were held at once"
    alpha, low = solve_from_a_list(old, film())
    assert new.alpha == alpha > 0 and abs(got - low) <= 0.05 and got >= TARGET_CONTRAST
