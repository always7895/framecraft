"""Transitions, look, captions that pop, and the flash limit."""
import time

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from PIL import Image, ImageDraw
from pydantic import ValidationError
from test_assembler import FONT, H, W, cut, needs_font, tl

from framecraft.audio.words import Words, estimate_words
from framecraft.media import Encoder, atomic_write_json, decode, probe, run, tool
from framecraft.post import grade, master_assembler
from framecraft.post.grade import Look, graded, read_cube
from framecraft.post.master_assembler import POP, Card, CardLayer, _frames, _over, assemble, captions
from framecraft.post.transitions import Transition
from framecraft.qa import flash_gate, vqa_gate
from framecraft.qa.structure_gate import text_contrast

KINDS = ("flash", "zoom", "whip", "dissolve", "slide")


def near(a, b):
    return float(np.abs(a.astype(int) - b).mean())


# ---------- transitions ----------
@needs_ffmpeg
@pytest.mark.parametrize("kind", KINDS)
def test_every_transition_keeps_the_length_and_the_cut(kind, make_video, tmp_path):
    a, b = make_video(moving(16, W, H)), make_video(moving(12, W, H, start=40))
    films = []
    for i, t in enumerate((None, Transition(kind=kind, frames=5))):
        assemble(tl([cut("a", 0, 9, a), cut("b", 10, 19, b, transition=t)], 20), tmp_path / f"{i}.mp4")
        assert probe(tmp_path / f"{i}.mp4")["frames"] == 20
        films.append(list(decode(tmp_path / f"{i}.mp4", W, H)))
    gap = [near(x, y) for x, y in zip(*films)]
    assert max(gap[:10]) < 3 and gap[10] > 8 and min(gap[10:13]) > 3 and max(gap[15:]) < 3


@needs_ffmpeg
def test_dissolve_and_slide_show_the_real_next_frames_and_refuse_a_short_clip(make_video):
    a, b = make_video(moving(14, W, H)), make_video([np.zeros((H, W, 3), np.uint8)] * 10)
    source = list(decode(a, W, H, fit="cover"))
    t = tl([cut("a", 0, 9, a), cut("b", 10, 19, b, transition={"kind": "dissolve", "frames": 4})], 20)
    assert t.handle(0) == 4 and t.handle(1) == 0 and t.source_errors() == []
    got = dict(_frames(t))
    for n in range(4):
        assert near(got[10 + n], source[10 + n] * (1 - (n + 1) / 5)) < 1  # frame 10 + n of the old clip, not a held frame 9
    assert all((x == got[i]).all() for i, x in _frames(t, 11, 12))  # from the middle of the transition on
    short = tl([cut("a", 0, 9, a, trim=1), cut("b", 10, 19, b, transition={"kind": "slide", "frames": 4})], 20)
    assert short.source_errors() == ["a: needs source frames 1..14, 4 of them for the slide into b, file has 14"]
    again = tl([cut("a", 0, 7, a), cut("b", 8, 11, a, trim=8, transition={"kind": "dissolve", "frames": 2})], 12)
    assert again.source_errors() == ["b: replays frames of a"]
    own = tl([cut("a", 0, 9, a, trim=4), cut("b", 10, 19, b, transition={"kind": "whip", "frames": 4})], 20)
    assert own.source_errors() == []  # needs nothing from its neighbour


@pytest.mark.parametrize("cuts", [
    [cut("a", 0, 9, transition={"kind": "dissolve"})], [cut("a", 0, 3), {"id": "b", "first": 4, "last": 9, "source": "x", "transition": {"kind": "zoom", "frames": 7}}],
    [{"id": "a", "first": 0, "last": 9, "source": "x", "enter": "dip", "transition": {"kind": "zoom"}}],
    [{"id": "a", "first": 0, "last": 9, "source": "x", "transition": {"kind": "zoom", "frames": 13}}],
    [{"id": "a", "first": 0, "last": 9, "source": "x", "transition": {"kind": "xfade"}}]])
def test_transitions_that_cannot_work_are_refused(cuts):
    with pytest.raises(ValidationError):
        tl(cuts, 10)


@needs_ffmpeg
@needs_font
def test_the_order_is_transition_look_cards_encoder(make_video, tmp_path, monkeypatch):
    seen = []

    def spy(owner, name):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda *a, **k: (seen.append(name), real(*a, **k))[1])

    for owner, name in ((master_assembler, "decode"), (master_assembler, "own"), (grade, "grain"), (CardLayer, "worst"), (CardLayer, "draw"), (Encoder, "write")):
        spy(owner, name)
    v = make_video(moving(3, W, H))
    assemble(tl([cut("a", 0, 2, v, transition={"kind": "flash", "frames": 3})], 3, look={"grain": 1}, cards=[Card(text="x", first=0, last=2)]), tmp_path / "o.mp4")
    film = seen[len(seen) - seen[::-1].index("decode") - 1:]
    assert film == ["decode"] + ["own", "grain", "draw", "write"] * 3
    assert seen.index("own") < seen.index("grain") < seen.index("worst")  # the solver sees the same pictures


# ---------- look ----------
def cube(path, n=2, rows=None, head=""):
    rows = [(r, g, b) for b in range(n) for g in range(n) for r in range(n)] if rows is None else rows
    path.write_text(f"{head}LUT_3D_SIZE {n}\n" + "\n".join(" ".join(f"{v / (n - 1)}" for v in r) for r in rows), encoding="utf-8")
    return path


@needs_ffmpeg
def test_a_lut_is_applied_from_any_file_name_and_never_reaches_ffmpeg_by_name(tmp_path, monkeypatch):
    f = cube(tmp_path / "a'b;[x],調色.cube", rows=[(b, g, r) for b in range(2) for g in range(2) for r in range(2)], head='TITLE "a"\n# note\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')
    frame = moving(1, 64, 48)[0]
    seen = []
    real = grade.subprocess.Popen
    monkeypatch.setattr(grade.subprocess, "Popen", lambda cmd, **k: (seen.append(cmd), real(cmd, **k))[1])
    got = list(graded(Look(lut=f), ((i, frame) for i in range(30)), 64, 48))
    assert [i for i, _ in got] == list(range(30)) and np.abs(got[7][1].astype(int) - frame[..., ::-1]).max() <= 1
    assert "調色" not in str(seen) and "lut3d=file=look.cube:interp=tetrahedral" in seen[0]


@pytest.mark.parametrize("text", ["", "LUT_1D_SIZE 2\n0 0 0\n1 1 1", "LUT_3D_SIZE 2\n0 0 0", "LUT_3D_SIZE 99", "LUT_3D_SIZE 2\n" + "2 0 0\n" * 8,
                                  "LUT_3D_SIZE 2\n" + "nan 0 0\n" * 8, "LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n" + "0 0 0\n" * 8, "LUT_3D_SIZE 2\n" + "0 0 0\n" * 9, "movie=x.mp4"])
def test_a_broken_cube_is_refused(text, tmp_path):
    f = tmp_path / "x.cube"
    f.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError):
        read_cube(f)
    assert Look(lut=f).errors()[0].startswith("lut x.cube: ") and Look(lut=tmp_path / "no.cube").errors() == ["missing lut no.cube"]


def test_look_limits():
    for bad in ({"grain": 3.1}, {"grain": -1}, {"lut": "sepia"}, {"lut": "x.png"}):
        with pytest.raises(ValidationError):
            Look(**bad)
    for name in ("warm_film", "cool_tech", "mono"):
        assert isinstance(Look(lut=name).lut, str) and grade.built_in(name).shape == (33**3, 3)


@needs_ffmpeg
def test_errors_of_the_clip_pass_through_the_lut(tmp_path):
    def broken():
        yield 0, np.zeros((48, 64, 3), np.uint8)
        raise RuntimeError("the clip is broken")
    with pytest.raises(RuntimeError, match="the clip is broken"):
        list(graded(Look(lut="mono"), broken(), 64, 48))
    started = graded(Look(lut="mono"), ((i, np.zeros((48, 64, 3), np.uint8)) for i in range(10**6)), 64, 48)
    next(started)
    started.close()  # and the thread ends


def test_grain_repeats_by_seed_and_frame():
    f = np.full((H, W, 3), 128, np.uint8)
    a, b, c, d = (grade.grain(f, Look(grain=3, seed=s), i) for s, i in ((1, 5), (1, 5), (1, 6), (2, 5)))
    assert (a == b).all() and (a != c).any() and (a != d).any() and (a[..., 0] == a[..., 2]).all()
    big = grade.grain(np.full((1920, 1080, 3), 128, np.uint8), Look(grain=3), 0).astype(float)
    assert 2.6 < big.std() < 3.1 and abs(big.mean() - 128) < 0.05 and a.astype(float).std() < 1.3


@needs_ffmpeg
@pytest.mark.parametrize("width, height", [(1080, 1920), (1280, 720), (540, 960), (360, 640)])
def test_the_most_grain_does_not_hide_a_still_picture(width, height, make_video, tmp_path):
    still = make_video(moving(1, width, height) * 30)
    out = tmp_path / "o.mp4"
    assemble(tl([cut("a", 0, 29, still)], 30, width=width, height=height, look={"grain": 3.0}), out)
    size = vqa_gate.SMALL if width < height else vqa_gate.SMALL[::-1]
    gray = np.stack(list(decode(out, *size, gray=True)))
    assert vqa_gate.static_runs(gray, 24, 0.6) == [(0, 29)] and vqa_gate.detect_frozen_background(gray, 24) == [(0, 29)]


# ---------- captions that pop ----------
@pytest.fixture
def words(tmp_path):
    def make(text, end=1.9):
        f = tmp_path / "words.json"
        atomic_write_json(f, Words(timing_source="script_estimated", words=tuple(estimate_words(text, "s", 0.0, end))).model_dump(mode="json"))
        return f
    return make


def layers(t):
    return [CardLayer(part, t, FONT, w) for c in t.cards for part, w in captions(c, t.fps)]


@needs_font
@pytest.mark.parametrize("backing", ["outline", "box", "edge_band", "clean_shadow"])
@pytest.mark.parametrize("width, height, text, area", [
    (W, H, "Jumpy fly word 每個字彈出來", {}), (362, 642, "奇偶寬度 odd widths", {}), (W, H, "貼邊文字彈跳 at the edge", {"top": 0, "bottom": 0, "left": 0, "right": 0})])
def test_the_tile_of_a_word_gives_the_pixels_of_the_whole_card(backing, width, height, text, area, words):
    t = tl([cut("a", 0, 47)], 48, width=width, height=height, safe_area=area, cards=[
        Card(mode="karaoke", words=words(text), first=0, last=47, size=0.11, backing=backing, word_motion="pop", second_line="第二行 second line", position="bottom")])
    rng, sizes = np.random.default_rng(1), set()
    for layer in layers(t):
        layer.alpha = 0.8
        odd = {(b[2] - b[0]) % 2 for b in (layer._extent(x, s) for x in layer._tokens for s in layer._fonts)}
        assert odd == {0, 1}
        for i in range(layer.card.first, layer.card.last + 1):
            frame = rng.integers(0, 256, (height, width, 3), np.uint8)
            tile, whole = frame.copy(), frame.copy()
            layer.draw(tile, i)
            m = layer.mask_at(i)
            # 1: the same mix over the whole crop. 2: the letters drawn by Pillow on an empty picture of full size
            whole[layer.crop] = _over(whole[layer.crop], layer._mix(1.0, layer.crop, m.lit))
            assert (tile == whole).all(), i
            scale = layer._popped[1] if layer._popped else 1.0
            sizes.add(scale)
            full = Image.fromarray(layer._base.copy())
            for k, at in enumerate(layer._at):
                ImageDraw.Draw(full).text(at, layer._tokens[k], font=layer._fonts[scale if k == m.lit else 1.0], fill=255, anchor="mm")
            assert (np.asarray(full, np.float32) / 255 == m.text).all(), i
            assert m.popped == (scale != 1.0)
            fresh = CardLayer(layer.card, t, FONT, layer.words)._zone(np.asarray(full))
            assert (fresh == m.zone).all()
    assert sizes == {1.0, *POP}


@needs_font
def test_a_popped_word_stays_in_its_room(words):
    t = tl([cut("a", 0, 47)], 48, cards=[Card(preset="bold_pop", mode="karaoke", words=words("寬寬寬 WWW jjj 字字"), first=0, last=47, size=0.12)])
    card = t.cards[0]
    assert (card.backing, card.word_motion, card.size) == ("outline", "pop", 0.12) and "preset" not in card.model_dump()
    for layer in layers(t):
        for k in range(len(layer.words)):
            most = np.zeros((H, W), np.uint8)
            layer._paste(most, (slice(0, H), slice(0, W)), k, max(POP))
            ys, xs = np.nonzero(most)
            y, x = layer.spots[k]
            assert y.start <= ys.min() and ys.max() < y.stop and x.start <= xs.min() and xs.max() < x.stop
            assert not any(a[0].start < y.stop and y.start < a[0].stop and a[1].start < x.stop and x.start < a[1].stop for a in layer.spots[:k])
        x0, y0, x1, y1 = layer.box
        assert all(a >= x0 and b >= y0 and c <= x1 and d <= y1 for a, b, c, d in layer.lines)


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("backing", ["outline", "box", "edge_band", "clean_shadow"])
def test_every_frame_of_a_pop_is_readable_after_encoding(backing, make_video, words, tmp_path):
    bright = make_video([np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(48, 540, 960)])
    card = Card(mode="karaoke", words=words("Every word pops 每個字彈跳"), first=0, last=47, size=0.1, backing=backing, word_motion="pop", second_line="第二行也要清楚")
    t, out = tl([cut("a", 0, 47, bright)], 48, width=540, height=960, look={"grain": 2.0}, cards=[card]), tmp_path / "o.mp4"
    assert assemble(t, out, FONT)["cards"][0]["contrast"] >= 5.2
    got = text_contrast(out, t, FONT)  # the lowest value of any frame, so every frame is at least this good
    assert got["karaoke_pop"] >= 4.5 and got["karaoke_highlight"] >= 4.5 and got["bottom"] >= 4.5, got


@needs_font
def test_a_thin_outline_also_needs_contrast_to_the_picture():
    def layer(size):
        return CardLayer(Card(text="細字", first=0, last=0, size=size, backing="outline"), tl([cut("a", 0, 0)], 1), FONT)

    white, dark = np.full((H, W, 3), 255, np.uint8), np.zeros((H, W, 3), np.uint8)
    thin, thick = layer(0.05), layer(0.15)
    assert thin.thin and not thick.thin
    assert thick.solve([white]) > 15 and thick.alpha == 1.0 and thin.solve([dark]) > 15
    with pytest.raises(ValueError, match="too thin to stand alone"):
        thin.solve([white])


def test_caption_fields_that_do_not_fit_are_refused():
    for bad in ({"text": "x", "word_motion": "pop"}, {"text": "x", "second_line": "y"}, {"text": "x", "preset": "somebody"}):
        with pytest.raises(ValidationError):
            Card(first=0, last=1, **bad)


@needs_font
def test_pop_costs_at_most_twice_the_time(words):
    f = words("Every single word pops up. 每個字都會彈出來。", 3.9)
    frames = [x.copy() for x in moving(1, 1080, 1920)] * 96
    took = {}
    for motion in ("none", "pop"):
        t = tl([cut("a", 0, 95)], 96, width=1080, height=1920, cards=[Card(mode="karaoke", words=f, first=0, last=95, size=0.085, backing="outline", word_motion=motion)])
        rounds = []
        for _ in range(3):
            begin = time.process_time()
            for layer in layers(t):
                layer.solve(frames[layer.card.first:layer.card.last + 1])
                for i in range(layer.card.first, layer.card.last + 1):
                    layer.draw(frames[i], i)
            rounds.append(time.process_time() - begin)
        took[motion] = min(rounds)
    assert took["pop"] <= 2 * took["none"], took


# ---------- flashes ----------
def strobe(hold, low=(20, 20, 20), high=(230, 230, 230), part=1.0):
    out = []
    for i in range(36):
        f = np.full((H, W, 3), 120, np.uint8)
        f[:round(H * part)] = high if i // hold % 2 else low
        out.append(f)
    return out


@needs_ffmpeg
@pytest.mark.parametrize("frames, fails", [
    (strobe(1), True), (strobe(3), True), (strobe(4), False), (strobe(2, (0, 0, 60), (0, 0, 230)), True), (strobe(2, part=0.2), True), (strobe(2, part=0.04), False),
    (moving(36, W, H), False), (strobe(2, (120, 120, 120), (135, 135, 135)), False)], ids=["12", "4", "3", "red", "fifth", "small", "texture", "faint"])
def test_flash_limit(frames, fails, make_video):
    r = vqa_gate.run_gate(make_video(frames), vqa_gate.Thresholds(width=W, height=H))
    assert any("FLASH_LIMIT" in x for x in r["fails"]) is fails is (r["flash"]["most_in_one_second"] > 3)


def test_a_light_that_wanders_is_not_a_flash():
    yy, xx = np.mgrid[0:320, 0:180]
    film = [np.repeat((230 * np.exp(-((xx - 90 - 60 * np.sin(i)) ** 2 + (yy - 160 - 110 * np.cos(i * 0.7)) ** 2) / 300))[..., None], 3, 2).astype(np.uint8) for i in range(48)]
    light = np.stack([flash_gate.tiles(f)[0] for f in film])
    assert flash_gate.flashes(flash_gate.turns(light, 0.1, lambda i, dark: dark < 0.8), 24).max() <= 3


@needs_ffmpeg
def test_no_gate_reads_a_transition_as_a_strobe(make_video, tmp_path):
    clips = [make_video(moving(24, W, H, start=30 * i)) for i in range(3)]
    t = tl([cut(str(i), 12 * i, 12 * i + 11, c, transition={"kind": "flash", "frames": 6} if i else None) for i, c in enumerate(clips)], 36)
    assemble(t, tmp_path / "o.mp4")
    assert flash_gate.run_gate(tmp_path / "o.mp4")["fails"] == []
    run([tool("ffmpeg"), "-v", "error", "-i", str(tmp_path / "o.mp4"), "-f", "null", "-"])
