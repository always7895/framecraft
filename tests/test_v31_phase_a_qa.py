"""Comprehensive v3.1.0 Phase A tests: LUT/letterbox/match_cuts, typography presets & polarity,
auto-shrink, BrandOverlay, subtitles ASS polarity/safe_area, and 5 zero-loophole QA upgrades
(both true-negative and true-positive coverage)."""
from __future__ import annotations

import cv2
import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import FONT, H, W, cut, needs_font, tl
from test_schema_versions import unknown_to_v1_3
from test_vqa import LOUD, scene

from reelforge.audio.voiceover import Captions
from reelforge.audio.words import Word, Words, estimate_words
from reelforge.backends.threejs_fx import SafeArea, rgb
from reelforge.media import decode, luminance
from reelforge.post import grade, subtitles
from reelforge.post.grade import BUILT_IN_LUTS, Look, active_window, graded, match_cut_gains
from reelforge.post.master_assembler import PRESETS, BrandOverlay, Card, CardLayer, Cut, assemble
from reelforge.qa import enforced_rules, hook_gate, structure_gate, visual_rhythm_gate, vqa_gate
from reelforge.qa.vqa_gate import Thresholds


def _save_words(path, text: str = "One two three four", end: float = 2.0):
    ws = tuple(estimate_words(text, "s", 0.0, end))
    path.write_text(Words(timing_source="manual", words=ws).model_dump_json(), encoding="utf-8")
    return path


def _stick_figure_frame(h: int, w: int, pose: int, *, bg: int = 245, ink: int = 20) -> np.ndarray:
    """Thin stick-figure on a clean sparse canvas whose frame-to-frame MAD can be < 0.6."""
    img = np.full((h, w, 3), bg, dtype=np.uint8)
    cx = w // 2 + int(round(12 * np.sin(pose * 0.45)))
    cy = h // 2
    # Head, torso, animated arms and legs spanning > 4 horizontal bands
    cv2.circle(img, (cx, cy - h // 5), max(4, w // 24), (ink, ink, ink), 2)
    cv2.line(img, (cx, cy - h // 5 + max(4, w // 24)), (cx, cy + h // 8), (ink, ink, ink), 2)
    arm_dy = int(round(h * 0.08 * np.sin(pose * 0.7)))
    cv2.line(img, (cx, cy - h // 12), (cx - w // 5, cy - h // 12 + arm_dy), (ink, ink, ink), 2)
    cv2.line(img, (cx, cy - h // 12), (cx + w // 5, cy - h // 12 - arm_dy), (ink, ink, ink), 2)
    leg_dx = int(round(w * 0.14 * np.cos(pose * 0.6)))
    cv2.line(img, (cx, cy + h // 8), (cx - max(6, abs(leg_dx)), cy + h // 3), (ink, ink, ink), 2)
    cv2.line(img, (cx, cy + h // 8), (cx + max(6, abs(leg_dx)), cy + h // 3), (ink, ink, ink), 2)
    return img


# ---------- 1. grade.py: LUTs, letterbox, match_cuts, Look Quiet ----------
def test_builtin_luts_preserve_existing_and_add_five_new():
    # Exact bit-identity check for warm_film, cool_tech, mono
    b, g, r = np.meshgrid(*[np.linspace(0, 1, grade.SIZE)] * 3, indexing="ij")
    x = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    y = (x @ [0.2126, 0.7152, 0.0722])[:, None]
    mono_ref = np.repeat(y * y * (3 - 2 * y) * 0.5 + y * 0.5, 3, axis=1)
    curve = 0.65 * x + 0.35 * x * x * (3 - 2 * x)
    warm_ref = (curve + (1 - y) ** 2 * y * 4 * np.array([-0.01, 0.01, 0.03]) + y * np.array([0.05, 0.015, -0.05])).clip(0, 1)
    cool_ref = (curve + (1 - y) ** 2 * y * 4 * np.array([-0.02, 0.005, 0.035]) + y * np.array([-0.03, 0.01, 0.03])).clip(0, 1)
    assert np.array_equal(grade.built_in("mono"), mono_ref)
    assert np.array_equal(grade.built_in("warm_film"), warm_ref)
    assert np.array_equal(grade.built_in("cool_tech"), cool_ref)

    tables = {}
    for name in BUILT_IN_LUTS:
        assert Look(lut=name).lut == name
        tbl = grade.built_in(name)
        assert tbl.shape == (33**3, 3) and np.isfinite(tbl).all()
        assert tbl.min() >= 0.0 and tbl.max() <= 1.0
        tables[name] = tbl
    # All 8 built-in LUTs produce distinct transforms
    for a in BUILT_IN_LUTS:
        for b_name in BUILT_IN_LUTS:
            if a != b_name:
                assert not np.allclose(tables[a], tables[b_name])


def test_look_quiet_letterbox_and_match_cuts_bounds():
    plain = Look(grain=1.0)
    assert "letterbox" not in plain.model_dump() and "match_cuts" not in plain.model_dump()
    assert Look.NEW == frozenset({"letterbox", "match_cuts"})

    assert active_window(1920, 1080, "none") == (0, 1080)
    y0, y1 = active_window(1920, 1080, "2.39:1")
    assert y0 > 100 and y1 < 980 and abs((1920 / (y1 - y0)) - 2.39) < 0.02
    y0_185, y1_185 = active_window(1920, 1080, "1.85:1")
    assert 0 < y0_185 < y0 and y1 < y1_185 < 1080

    # Letterbox bars are deterministic pure black even with grain
    bright = np.full((320, 180, 3), 180, dtype=np.uint8)
    out_frames = list(graded(Look(grain=2.0, letterbox="2.39:1"), iter([(0, bright)]), 180, 320))
    lb_y0, lb_y1 = active_window(180, 320, "2.39:1")
    out = out_frames[0][1]
    assert out[:lb_y0].max() == 0 and out[lb_y1:].max() == 0 and out[lb_y0:lb_y1].mean() > 150

    # Cross-cut matching stays strictly within +-12%
    ref = np.full((64, 64, 3), (120, 120, 120), dtype=np.uint8)
    very_dark = np.full((64, 64, 3), (30, 30, 30), dtype=np.uint8)
    very_bright = np.full((64, 64, 3), (240, 240, 240), dtype=np.uint8)
    g_up = match_cut_gains(ref, very_dark)
    g_dn = match_cut_gains(ref, very_bright)
    assert g_up[0] == pytest.approx(1.12, abs=1e-5) and all(0.88 <= v <= 1.12 for v in g_up)
    assert g_dn[0] == pytest.approx(0.88, abs=1e-5) and all(0.88 <= v <= 1.12 for v in g_dn)
    assert match_cut_gains(ref, ref) == (1.0, 1.0, 1.0)

    seq = [(0, ref), (1, ref), (2, very_dark), (3, very_dark)]
    matched = list(graded(Look(match_cuts=True), iter(seq), 64, 64, cut_starts={0, 2}))
    assert np.array_equal(matched[0][1], ref)
    assert matched[2][1].mean() > very_dark.mean() and matched[2][1].mean() <= very_dark.mean() * 1.14


# ---------- 2. Typography presets, polarity safety, auto-shrink, BrandOverlay, subtitles ----------
def test_presets_and_karaoke_polarity_safety_without_mutating_text_cards():
    assert PRESETS["bold_pop"] == {"backing": "outline", "word_motion": "pop", "size": 0.085}
    for name in ("bold_pop", "cinema_minimal", "pastel_ink", "handwritten_note", "anime_outline", "ad_packshot"):
        c = Card(preset=name, mode="karaoke", words="w.json", first=0, last=10)
        cap = Captions(preset=name)
        assert (c.color, c.highlight_color, c.backing) == (cap.color, cap.highlight_color, cap.backing)

    # Auto dark highlight for dark ink on karaoke / Captions ONLY
    dark_k = Card(mode="karaoke", words="w.json", first=0, last=10, color="#1A1C1E")
    assert dark_k.highlight_color == "#A61C3C"
    assert Captions(color="#2B302C").highlight_color == "#A61C3C"

    # mode="text" MUST NOT be mutated (preserves Quiet v1.3 compatibility)
    dark_text = Card(text="Dark title", first=0, last=10, color="#1A1C1E")
    assert "highlight_color" not in dark_text.model_dump()
    assert unknown_to_v1_3(dark_text) == set()

    # Cross-polarity pair raises ValueError at schema validation time
    with pytest.raises(ValidationError, match="polarity"):
        Card(mode="karaoke", words="w.json", first=0, last=10, color="#1A1C1E", highlight_color="#FFC83D")
    with pytest.raises(ValidationError, match="polarity"):
        Captions(color="#FFFFFF", highlight_color="#1A1C1E")
    with pytest.raises(ValidationError, match="polarity"):
        Card(preset="pastel_ink", mode="karaoke", words="w.json", first=0, last=10, highlight_color="#FFE03D")

    # Same-side #FFFFFF + #767676 stays untouched for CardLayer.solve()
    same_side = Card(mode="karaoke", words="w.json", first=0, last=10, highlight_color="#767676")
    assert same_side.color == "#FFFFFF" and same_side.highlight_color == "#767676"


@needs_ffmpeg
@needs_font
def test_dark_ink_karaoke_pastel_ink_passes_wcag(make_video, tmp_path):
    light_bg = [np.full((H, W, 3), 235, dtype=np.uint8) for _ in range(24)]
    v = make_video(light_bg)
    wf = _save_words(tmp_path / "w.json", "Dark ink karaoke test", end=1.0)
    t = tl([cut("a", 0, 23, v)], 24, cards=[Card(preset="pastel_ink", mode="karaoke", words=wf, first=0, last=23)])
    out = tmp_path / "pastel.mp4"
    rep = assemble(t, out, FONT)
    assert rep["cards"][0]["contrast"] >= 5.2
    tc = structure_gate.text_contrast(out, t, FONT)
    assert tc["karaoke_text"] >= 4.5 and tc["karaoke_highlight"] >= 4.5


@needs_font
def test_cardlayer_auto_shrinks_long_word_with_right_019():
    t = tl([cut("a", 0, 0)], 1, safe_area=SafeArea(left=0.08, right=0.19, top=0.12, bottom=0.20))
    # Single long word that overflows at size=0.095 with right=0.19, but fits after auto-shrink (>= 0.045)
    layer = CardLayer(Card(text="Electroencephalogram", first=0, last=0, size=0.095), t, FONT)
    x0, y0, x1, y1 = layer.box
    assert all(a >= x0 and b >= y0 and c <= x1 and d <= y1 for a, b, c, d in layer.lines)
    # Truly impossible card still fails safe-area validation
    with pytest.raises(ValueError, match="safe area"):
        CardLayer(Card(text="W" * 60, first=0, last=0, size=0.2), t, FONT)


@needs_ffmpeg
@needs_font
def test_brand_overlay_and_cut_cadence_schema_quiet(make_video, tmp_path):
    v = make_video(moving(24, W, H))
    base_tl = tl([cut("a", 0, 23, v)], 24)
    assert unknown_to_v1_3(base_tl) == set()
    assert "cadence" not in base_tl.cuts[0].model_dump()
    assert "brand" not in base_tl.model_dump()

    branded = base_tl.model_copy(
        update={
            "cuts": (Cut(id="a", first=0, last=23, source=v, cadence=2, camera="2d_plate"),),
            "brand": BrandOverlay(
                watermark_text="STUDIO",
                watermark_position="top_right",
                end_card_title="Follow For More",
                end_card_cta="Link in bio",
                end_card_frames=6,
            ),
        }
    )
    assert unknown_to_v1_3(branded) == {"Cut.cadence", "Timeline.brand"}
    out = tmp_path / "branded.mp4"
    assemble(branded, out, FONT)
    got = list(decode(out, W, H))
    src = list(decode(v, W, H))
    assert len(got) == 24
    # End card darkens frame 22 relative to source, while frame 2 stays bright outside watermark
    assert got[22].mean() < src[22].mean() - 25
    # Watermark stays strictly inside safe area (top margin y < 0.12*H untouched at frame 2)
    top_margin = round(branded.safe_area.top * H)
    assert np.abs(got[2][:top_margin - 2].astype(int) - src[2][:top_margin - 2]).mean() < 5


def test_subtitles_ass_dark_outline_and_safe_area():
    w = Words(timing_source="manual", words=tuple(estimate_words("Hello world", "s", 0.0, 1.0)))
    light_ass = subtitles.ass(w, 1080, 1920, color="#FFFFFF")
    assert ",&H00000000,&H80000000," in light_ass

    dark_ass = subtitles.ass(w, 1080, 1920, color="#2B302C", highlight_color="#A61C3C")
    assert ",&H00FFFFFF,&H80FFFFFF," in dark_ass
    assert luminance(rgb("#2B302C")) <= 0.18

    sa_ass = subtitles.ass(w, 1000, 2000, safe_area=SafeArea(left=0.08, right=0.19, top=0.12, bottom=0.22), position="bottom")
    style_line = next(ln for ln in sa_ass.splitlines() if ln.startswith("Style: "))
    cols = style_line.split(",")
    # MarginL, MarginR, MarginV are columns -4, -3, -2
    assert (int(cols[-4]), int(cols[-3]), int(cols[-2])) == (80, 190, 440)


# ---------- 3. Upgrade 1: Cadence-aware duplicate & hook ----------
@needs_ffmpeg
def test_cadence_on_twos_passes_but_stuck_5_frames_fails(make_video):
    # True-negative: genuine anime on-twos [A, A, B, B, C, C, ...]
    base = moving(24, W, H)
    on_twos = [f for f in base for _ in range(2)]  # 48 frames
    v_twos = make_video(on_twos, audio=LOUD)
    t_twos = tl([cut("a", 0, 47, v_twos, cadence=2)], 48)
    r_ok = vqa_gate.run_gate(v_twos, Thresholds(width=W, height=H), timeline=t_twos)
    assert r_ok["duplicates"] == [] and r_ok["fails"] == [], r_ok

    # Structure hook density at step k=2 passes cleanly
    sr_ok = structure_gate.run_gate(v_twos, structure_gate.StructurePolicy(min_shots=1), timeline=t_twos)
    assert sr_ok["hook"]["density"] >= 0.9 and sr_ok["fails"] == [], sr_ok

    # True-positive: cadence=2 stuck 5 frames STILL HARD FAILS duplicate_frames!
    stuck = list(on_twos)
    stuck[10:15] = [stuck[10]] * 5
    v_stuck = make_video(stuck, audio=LOUD)
    t_stuck = tl([cut("a", 0, 47, v_stuck, cadence=2)], 48)
    r_bad = vqa_gate.run_gate(v_stuck, Thresholds(width=W, height=H), timeline=t_stuck)
    assert r_bad["duplicates"] and any("duplicate" in f for f in r_bad["fails"]), r_bad

    # True-negative: cadence=3 on-threes passes
    on_threes = [f for f in moving(16, W, H) for _ in range(3)]  # 48 frames
    v_threes = make_video(on_threes, audio=LOUD)
    t_threes = tl([cut("a", 0, 47, v_threes, cadence=3)], 48)
    r_t3 = vqa_gate.run_gate(v_threes, Thresholds(width=W, height=H), timeline=t_threes)
    assert r_t3["duplicates"] == [] and r_t3["fails"] == [], r_t3


# ---------- 4. Upgrade 2: camera="2d_plate" ----------
@needs_ffmpeg
def test_camera_2d_plate_downgrades_only_frozen_bg_not_static_or_dups(make_video):
    # True-negative: moving character over frozen painted 2D plate passes with warning
    film = [np.repeat(f[..., None], 3, 2) for f in scene(36, size=(H, W))]
    v_plate = make_video(film, audio=LOUD)
    t_plate = tl([cut("a", 0, 35, v_plate, camera="2d_plate")], 36)
    r_ok = vqa_gate.run_gate(v_plate, Thresholds(width=W, height=H), timeline=t_plate)
    assert r_ok["fails"] == [] and r_ok["frozen_background"] == []
    assert any("2d_plate" in w for w in r_ok["warnings"])

    # True-positive 1: 2d_plate with static run > 1s STILL HARD FAILS static_runs!
    frozen_all = [film[0]] * 36
    v_static = make_video(frozen_all, audio=LOUD)
    t_static = tl([cut("a", 0, 35, v_static, camera="2d_plate")], 36)
    r_static = vqa_gate.run_gate(v_static, Thresholds(width=W, height=H), timeline=t_static)
    assert r_static["static"] and any("static" in f for f in r_static["fails"]), r_static

    # True-positive 2: 2d_plate with duplicate frames STILL HARD FAILS duplicate_frames!
    dup_film = list(film)
    dup_film[12] = dup_film[11]
    v_dup = make_video(dup_film, audio=LOUD)
    t_dup = tl([cut("a", 0, 35, v_dup, camera="2d_plate")], 36)
    r_dup = vqa_gate.run_gate(v_dup, Thresholds(width=W, height=H), timeline=t_dup)
    assert r_dup["duplicates"] and any("duplicate" in f for f in r_dup["fails"]), r_dup


# ---------- 5. Upgrade 3: Sparse-canvas active-stroke motion ----------
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("pos", ["bottom", "center", "top"])
def test_sparse_canvas_stick_figure_passes_and_dead_plus_karaoke_still_fails(pos, make_video, tmp_path):
    # True-negative: live stick-figure moving across sparse white canvas passes BOTH with and without Timeline
    live_frames = [_stick_figure_frame(H, W, i) for i in range(48)]
    v_live = make_video(live_frames, audio=LOUD)
    if pos == "bottom":
        r_no_tl = vqa_gate.run_gate(v_live, Thresholds(width=W, height=H))
        assert r_no_tl["static"] == [] and r_no_tl["fails"] == [], r_no_tl
        sr_no_tl = structure_gate.run_gate(v_live, structure_gate.StructurePolicy(min_shots=1))
        assert sr_no_tl["static"] == [] and sr_no_tl["fails"] == [], sr_no_tl

    # True-positive: DEAD stick-figure + moving karaoke subtitles STILL 100% FAILS (with AND without Timeline!)
    dead_base = _stick_figure_frame(H, W, 0)
    v_dead_src = make_video([dead_base] * 48, audio=LOUD)
    words = [Word(word=f"W{i} ", start_s=i * 0.25, end_s=(i + 1) * 0.25, segment_id="s", line_idx=i // 2) for i in range(8)]
    wf = tmp_path / f"dead_{pos}.json"
    wf.write_text(Words(timing_source="manual", words=words).model_dump_json(), encoding="utf-8")
    t_dead = tl(
        [cut("a", 0, 47, v_dead_src)],
        48,
        audio=v_dead_src,
        cards=[Card(preset="bold_pop", mode="karaoke", words=wf, first=0, last=47, position=pos)],
    )
    out_dead = tmp_path / f"dead_karaoke_{pos}.mp4"
    assemble(t_dead, out_dead, FONT)

    # With Timeline -> MUST FAIL static
    r_dead_tl = vqa_gate.run_gate(out_dead, Thresholds(width=W, height=H), timeline=t_dead)
    assert r_dead_tl["static"] and any("static" in f for f in r_dead_tl["fails"]), r_dead_tl
    # Without Timeline -> MUST ALSO FAIL static (12-band anti-subtitle guard!)
    r_dead_no_tl = vqa_gate.run_gate(out_dead, Thresholds(width=W, height=H))
    assert r_dead_no_tl["static"] and any("static" in f for f in r_dead_no_tl["fails"]), r_dead_no_tl
    # Structure gate -> MUST ALSO FAIL hook/static
    sr_dead = structure_gate.run_gate(out_dead, structure_gate.StructurePolicy(min_shots=1), timeline=t_dead, font=FONT)
    assert sr_dead["verdict"] == "FAIL" and sr_dead["static"], sr_dead

    # Also verify 2-line bold_pop karaoke on dead stick-figure STILL FAILS with Timeline
    if pos == "bottom":
        words_2l = [Word(word=f"Word{i} ", start_s=i * 0.25, end_s=(i + 1) * 0.25, segment_id="s", line_idx=i // 4) for i in range(8)]
        wf2 = tmp_path / "dead_2line.json"
        wf2.write_text(Words(timing_source="manual", words=words_2l).model_dump_json(), encoding="utf-8")
        t_dead2 = tl([cut("a", 0, 47, v_dead_src)], 48, audio=v_dead_src, cards=[Card(preset="bold_pop", mode="karaoke", words=wf2, first=0, last=47, position="bottom")])
        out_dead2 = tmp_path / "dead_2line.mp4"
        assemble(t_dead2, out_dead2, FONT)
        r_dead2 = vqa_gate.run_gate(out_dead2, Thresholds(width=W, height=H), timeline=t_dead2)
        assert r_dead2["static"] and any("static" in f for f in r_dead2["fails"]), r_dead2


@needs_ffmpeg
@needs_font
def test_delicate_low_mad_stick_figure_and_edge_band_not_masked(make_video, tmp_path):
    """A delicate stick-figure with whole-frame MAD < 0.6 passes sparse-canvas QA even under an edge_band card."""
    def delicate(pose: int) -> np.ndarray:
        img = np.full((H, W, 3), 245, dtype=np.uint8)
        # Thin animated stroke spanning vertical bands with whole-frame MAD < 0.6 (< static_mad)
        x = W // 2 + int(round(8 * np.sin(pose * 0.6)))
        cv2.line(img, (x, H // 4), (x, int(H * 0.72)), (185, 185, 185), 2)
        cv2.line(img, (x - 16, H // 2), (x + 16, H // 2 + int(round(10 * np.cos(pose * 0.6)))), (185, 185, 185), 2)
        return img

    frames = [delicate(i) for i in range(48)]
    # Verify naive whole-frame MAD is genuinely below static_mad=0.6 on analysis 180x320 frames
    g0 = cv2.resize(cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY), (180, 320), interpolation=cv2.INTER_AREA)
    g1 = cv2.resize(cv2.cvtColor(frames[1], cv2.COLOR_BGR2GRAY), (180, 320), interpolation=cv2.INTER_AREA)
    assert float(np.abs(g1.astype(np.int16) - g0).mean()) < 0.6

    v_src = make_video(frames, audio=LOUD)
    t = tl([cut("a", 0, 47, v_src)], 48, audio=v_src, cards=[Card(text="Caption", first=0, last=47, position="bottom", backing="edge_band")])
    out = tmp_path / "delicate_edge_band.mp4"
    assemble(t, out, FONT)
    r = vqa_gate.run_gate(out, Thresholds(width=W, height=H), timeline=t)
    assert r["static"] == [] and r["fails"] == [], r
    sr = structure_gate.run_gate(out, structure_gate.StructurePolicy(min_shots=1), timeline=t, font=FONT)
    assert sr["static"] == [] and sr["fails"] == [], sr


# ---------- 6. Upgrade 4: Letterbox active-window crop ----------
@needs_ffmpeg
def test_letterbox_239_passes_normal_and_black_center_still_fails(make_video, tmp_path):
    # True-negative: 2.39:1 letterboxed moving film passes vqa_gate & hook_gate without false HOOK_BLACK
    src_live = make_video(moving(48, W, H), audio=LOUD)
    t_live = tl([cut("a", 0, 47, src_live)], 48, audio=src_live, look=Look(letterbox="2.39:1"))
    out_live = tmp_path / "lb_live.mp4"
    assemble(t_live, out_live)
    r_vqa = vqa_gate.run_gate(out_live, Thresholds(width=W, height=H), timeline=t_live)
    assert r_vqa["black"] == [] and r_vqa["frozen_background"] == [] and r_vqa["fails"] == [], r_vqa
    r_hook = hook_gate.run_gate(out_live, timeline=t_live)
    assert r_hook["black"] == [] and r_hook["fails"] == [], r_hook

    # True-positive: 2.39:1 letterboxed film with FULL BLACK central active frames STILL 100% FAILS!
    dark_seq = moving(48, W, H)
    dark_seq[4:10] = [np.zeros((H, W, 3), dtype=np.uint8)] * 6
    src_blk = make_video(dark_seq, audio=LOUD)
    t_blk = tl([cut("a", 0, 47, src_blk)], 48, audio=src_blk, look=Look(letterbox="2.39:1"))
    out_blk = tmp_path / "lb_black_center.mp4"
    assemble(t_blk, out_blk)
    r_vqa_bad = vqa_gate.run_gate(out_blk, Thresholds(width=W, height=H), timeline=t_blk)
    assert r_vqa_bad["black"] and any("black" in f for f in r_vqa_bad["fails"]), r_vqa_bad
    r_hook_bad = hook_gate.run_gate(out_blk, timeline=t_blk)
    assert r_hook_bad["black"] and any("HOOK_BLACK" in f for f in r_hook_bad["fails"]), r_hook_bad


# ---------- 7. Upgrade 5: Low-saturation spatial luma + Sobel edge grid ----------
def test_visual_rhythm_spatial_sobel_distinguishes_monochrome_and_catches_repeats():
    # 4 distinct monochrome / stick-figure MG shots on identical white canvas
    def shot(kind: str) -> np.ndarray:
        im = np.full((320, 180, 3), 245, dtype=np.uint8)
        if kind == "top_left_circle":
            cv2.circle(im, (45, 70), 32, (20, 20, 20), 4)
        elif kind == "bottom_right_box":
            cv2.rectangle(im, (95, 200), (165, 290), (20, 20, 20), 4)
        elif kind == "center_cross":
            cv2.line(im, (30, 160), (150, 160), (20, 20, 20), 4)
            cv2.line(im, (90, 90), (90, 230), (20, 20, 20), 4)
        elif kind == "diagonal_stripes":
            for k in range(0, 180, 22):
                cv2.line(im, (k, 10), (179, 310 - k), (20, 20, 20), 3)
        return im

    distinct = [shot("top_left_circle"), shot("bottom_right_box"), shot("center_cross"), shot("diagonal_stripes")]
    hists = [visual_rhythm_gate._frame_hist(f) for f in distinct]
    assert all(h.shape == (160,) and h.dtype == np.float32 for h in hists)
    labels = visual_rhythm_gate._cluster_hists(hists)
    res_ok = visual_rhythm_gate.analyze_sequence(labels, [1.5, 2.2, 1.8, 2.5], visual_rhythm_gate.PRESETS["viral_short"])
    assert res_ok["unique_clusters"] == 4 and res_ok["verdict"] == "PASS", res_ok

    # True-positive: truly repeated monochrome shots STILL collapse and FAIL!
    repeated = [shot("top_left_circle")] * 5
    rep_labels = visual_rhythm_gate._cluster_shot_frames(repeated)
    res_bad = visual_rhythm_gate.analyze_sequence(rep_labels, [2.0] * 5, visual_rhythm_gate.PRESETS["viral_short"])
    assert res_bad["unique_clusters"] == 1 and res_bad["verdict"] == "FAIL", res_bad


# ---------- 8. enforced_rules.py: photorealistic allowed, filler still blocked ----------
def test_enforced_rules_allows_photorealistic_and_keeps_filler_banned():
    assert "photorealistic" not in enforced_rules.BANNED_PROMPT_WORDS
    ok = enforced_rules.lint_prompt(
        "Photorealistic ceramic mug steaming on oak desk",
        cause="Rising steam drifts upward in cool morning air",
    )
    assert ok["verdict"] == "PASS" and ok["fails"] == []
    for filler in ("8k", "masterpiece", "best quality", "trending on artstation"):
        bad = enforced_rules.lint_prompt(f"A {filler} sunset over water", cause="Wind ripples the surface")
        assert bad["verdict"] == "FAIL" and any("PROMPT_FILLER_WORDS" in f for f in bad["fails"])


# ---------- 9. Carbon Review Regression Tests ----------
@needs_ffmpeg
@needs_font
def test_textured_dead_2d_plate_on_twos_plus_popping_karaoke_still_fails(make_video, tmp_path):
    """MUST-FIX #1: 48 identical textured cel frames with camera='2d_plate', cadence=2 + anime_outline karaoke MUST FAIL."""
    rng = np.random.default_rng(99)
    # Richly textured cel frame (flat_tile_share < 0.80)
    tex = np.kron(rng.integers(30, 220, (H // 8, W // 8, 3), dtype=np.uint8), np.ones((8, 8, 1), dtype=np.uint8))[:H, :W]
    v_src = make_video([tex] * 48, audio=LOUD)
    # Popping karaoke changing every ~6 frames (0.25s)
    words = [Word(word=f"Cel{i} ", start_s=i * 0.25, end_s=(i + 1) * 0.25, segment_id="s", line_idx=i // 4) for i in range(8)]
    wf = tmp_path / "cel_pop.json"
    wf.write_text(Words(timing_source="manual", words=words).model_dump_json(), encoding="utf-8")
    t = tl(
        [cut("a", 0, 47, v_src, camera="2d_plate", cadence=2)],
        48,
        audio=v_src,
        cards=[Card(preset="anime_outline", mode="karaoke", words=wf, first=0, last=47, position="bottom")],
    )
    out = tmp_path / "dead_cel_karaoke.mp4"
    assemble(t, out, FONT)

    r_vqa = vqa_gate.run_gate(out, Thresholds(width=W, height=H), timeline=t)
    assert r_vqa["static"] and r_vqa["duplicates"] and r_vqa["verdict"] == "FAIL", r_vqa

    r_struct = structure_gate.run_gate(out, structure_gate.StructurePolicy(min_shots=1), timeline=t, font=FONT)
    assert r_struct["static"] and r_struct["hook"]["density"] < 0.1 and r_struct["verdict"] == "FAIL", r_struct


@needs_ffmpeg
@needs_font
def test_brand_overlay_end_card_runs_under_cards_and_passes_wcag(tmp_path):
    """MUST-FIX #2 + POLISH #5: BrandOverlay end-card renders under cards so WCAG >= 4.5 passes; whitespace strings ignored."""
    from reelforge.pipeline.autopilot import DEMO, Autopilot, Brief

    raw = DEMO.read_bytes()
    brief = Brief.model_validate_json(raw).model_copy(
        update={
            "brand": BrandOverlay(
                watermark_text="RF",
                watermark_position="top_right",
                end_card_title="Follow Us",
                end_card_cta="Link in bio",
                end_card_frames=12,
            )
        }
    )
    rep = Autopilot(brief, tmp_path / "demo_brand").run()
    assert rep["status"] == "HOLD", rep
    contrast_scores = rep["stages"][7]["films"]["A"]["structure"]["contrast"]
    assert min(v for v in contrast_scores.values() if v is not None) >= 4.5, contrast_scores

    # POLISH #5: whitespace-only end_card_title / end_card_cta must NOT paint an empty dark curtain
    from reelforge.post.master_assembler import _BrandPainter

    ws_tl = tl([cut("a", 0, 11)], 12, brand=BrandOverlay(end_card_title="   ", end_card_cta="\t ", end_card_frames=6))
    painter = _BrandPainter(ws_tl, FONT)
    assert painter._ec is None and painter.end_start > ws_tl.total_frames


@needs_ffmpeg
def test_visual_rhythm_check_video_crops_239_letterbox_active_window(make_video, tmp_path):
    """MUST-FIX #4: 4 distinct procedural shots with Look(letterbox='2.39:1') PASS check_video (unique_clusters == 4)."""
    from reelforge.backends.base import JobSpec
    from reelforge.backends.procedural import ProceduralBackend

    proc = ProceduralBackend(tmp_path / "proc")
    specs = (
        ("nebula", 36, {"dark": "#0A1024", "mid": "#2E5BFF", "light": "#8FE3FF"}),
        ("caustics", 48, {"dark": "#0C261C", "mid": "#1E9E6A", "light": "#9CF5C8"}),
        ("ribbons", 30, {"dark": "#2A0B18", "mid": "#D6336C", "light": "#FF9EC4"}),
        ("network", 42, {"dark": "#261B08", "mid": "#D98A16", "light": "#FFE08A"}),
    )
    cuts_list = []
    cursor = 0
    for idx, (eff, nf, pal) in enumerate(specs):
        res = proc.submit(JobSpec(id=f"s{idx}", project="p", kind="fx", width=W, height=H, fps=24, num_frames=nf, seed=idx + 1, params={"effect": eff, **pal}))
        cuts_list.append(Cut(id=f"c{idx}", first=cursor, last=cursor + nf - 1, source=res.outputs[0]))
        cursor += nf
    t = tl(cuts_list, cursor, look=Look(letterbox="2.39:1"))
    out = tmp_path / "lb_4shots.mp4"
    tl_path = tmp_path / "lb_4shots.timeline.json"
    assemble(t, out)
    tl_path.write_text(t.model_dump_json(), encoding="utf-8")

    r_tl = visual_rhythm_gate.check_video(out, timeline_path=tl_path, preset="viral_short")
    assert r_tl["unique_clusters"] == 4 and r_tl["verdict"] == "PASS", r_tl

    # Without timeline_path: auto-detected letterbox crop also preserves 4 distinct shots
    r_no_tl = visual_rhythm_gate.check_video(out, preset="viral_short")
    assert r_no_tl["unique_clusters"] >= 4 and r_no_tl["verdict"] == "PASS", r_no_tl
