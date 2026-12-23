"""Render the three GIFs in docs/assets/ with the real pipeline: films are rendered, assembled, encoded and measured in the same run.

  python tools/render_showcase_gifs.py [--only NAME]      NAME: demo_3d_card, demo_karaoke_wcag or demo_qa_gates

Every number on the pictures is read from a gate. demo_3d_card needs Chromium (playwright); the others need FFmpeg only.
"""
from __future__ import annotations

import argparse
import contextlib
import tempfile
from pathlib import Path

import numpy as np
from make_demos import AMBER, BG, DIM, GREEN, INK, LINE, PANEL, ROSE, TEAL, WARM, Board, clip, gif

from framecraft.audio.words import Words, estimate_words
from framecraft.backends import JobSpec
from framecraft.backends.procedural import ProceduralSpec, painter
from framecraft.media import Encoder, atomic_write_json, decode
from framecraft.post.master_assembler import Card, CardLayer, Cut, Timeline, assemble
from framecraft.qa import structure_gate, vqa_gate

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
W, H = 720, 1280
MAX_BYTES = 1_200_000


def save(frames: list[np.ndarray], fps: int, name: str) -> None:
    """The most colours that fit the size limit and whose bytes pass the privacy scan, see gif()."""
    for colors in (128, 96, 72, 56, 40):
        with contextlib.suppress(RuntimeError):
            gif(frames, fps, OUT / f"{name}.gif", colors)
            if (OUT / f"{name}.gif").stat().st_size <= MAX_BYTES:
                print(f"{name}: {colors} colours")
                return
    (OUT / f"{name}.gif").unlink(missing_ok=True)
    raise RuntimeError(f"{name}.gif is larger than {MAX_BYTES} bytes or does not pass the privacy scan")


def demo_3d_card(work: Path) -> None:
    from framecraft.backends.threejs_fx import ThreeJsBackend
    n = 72
    shots = []
    for i, (shape, color, seed) in enumerate((("torus", "#C9D2D6", 7), ("sphere", "#E8B26A", 11))):
        shots.append(ThreeJsBackend(work).submit(JobSpec(id=f"solid-{i}", project="demo", kind="fx", width=1080, height=1920, fps=24, num_frames=n // 2, seed=seed, params={
            "subject": {"shape": shape, "color": color, "metalness": 0.5}, "effects": {"caustics": 1.3, "volumetric": 1.0, "particles": 320, "glow": 1.4}})).outputs[0])
    cards = [Card(text="Real 3D, lit by code\n真 3D，程式打光", first=2, last=35, backing="edge_band", motion="rise", motion_frames=8, size=0.075),
             Card(text="Text you can read\n字卡清楚可讀", first=38, last=71, position="top", backing="edge_band", motion="rise", motion_frames=8, size=0.075)]
    tl = Timeline(width=W, height=H, total_frames=n, cuts=[Cut(id=f"s{i}", first=36 * i, last=36 * i + 35, source=s) for i, s in enumerate(shots)], cards=cards)
    film = work / "solid.mp4"
    made, got = assemble(tl, film), structure_gate.text_contrast(film, tl)
    w, h, frames = 306, 544, []
    for i, f in enumerate(decode(film, w, h)):
        if i % 3:
            continue
        b, on = Board(w + 366, h + 24), i // 36
        b.text(w + 36, 26, "3D shot + clean card", 24)
        b.text(w + 36, 62, "3D 鏡頭與乾淨字卡", 19, DIM)
        for k, (layer, zh) in enumerate((("bottom", "下層字卡"), ("top", "上層字卡"))):
            y, lit = 110 + 138 * k, k == on
            b.box(w + 36, y, w + 342, y + 122, fill="#1B2733" if lit else PANEL, outline=GREEN if lit else LINE)
            b.text(w + 54, y + 14, f"{layer}  {zh}", 17, INK if lit else DIM)
            b.text(w + 54, y + 44, f"{got[layer]:.2f} : 1", 36, GREEN if lit else DIM)
            b.text(w + 54, y + 94, f"edge_band, strength {made['cards'][k]['backing']:.2f}", 14, DIM)
        b.text(w + 36, 398, "Lowest contrast in any frame,", 16, DIM)
        b.text(w + 36, 420, "measured on the encoded film.", 16, DIM)
        b.text(w + 36, 448, "編碼後成片逐幀實測的最低值", 16, DIM)
        b.text(w + 36, 484, "WCAG AA: 4.5", 18, AMBER)
        b.text(w + 36, 520, "engine: threejs, CPU", 15, DIM)
        page = b.pixels()
        page[12:12 + h, 12:12 + w] = f
        frames.append(page)
    save(frames, 8, "demo_3d_card")


def demo_karaoke_wcag(work: Path) -> None:
    lines = (("en", "Every word lights up on time.", 0.1, 1.9), ("zh", "每個字，都準時亮起來。", 2.1, 3.9))
    words = Words(timing_source="script_estimated", words=tuple(w for k, text, a, z in lines for w in estimate_words(text, k, a, z)))
    path = work / "words.json"
    atomic_write_json(path, words.model_dump(mode="json"))
    films = [clip(work, "ka-1", "ribbons", 48, 9, **WARM), clip(work, "ka-2", "caustics", 48, 1, speed=0.7, **TEAL)]
    tl = Timeline(width=W, height=H, total_frames=96, cuts=[Cut(id=f"k{i}", first=48 * i, last=48 * i + 47, source=f) for i, f in enumerate(films)],
                  cards=[Card(mode="karaoke", words=path, first=0, last=95, backing="edge_band", size=0.085)])
    film = work / "karaoke.mp4"
    assemble(tl, film)
    got, card = structure_gate.text_contrast(film, tl), tl.cards[0]
    w, h, frames = 306, 544, []
    for i, f in enumerate(decode(film, w, h)):
        if i % 4:
            continue
        b, at = Board(w + 366, h + 24), (i + 0.5) / 24
        now = next((x.word.strip() for x in words.words if x.start_s <= at < x.end_s), "")
        b.text(w + 36, 26, "Karaoke captions", 24)
        b.text(w + 36, 62, "逐詞高亮字幕", 19, DIM)
        b.box(w + 36, 104, w + 342, 206)
        b.text(w + 54, 116, "spoken now  正在唸", 15, DIM)
        b.text(w + 54, 144, now or "...", 34, card.highlight_color if now else DIM)
        for k, (key, name, color) in enumerate((("karaoke_highlight", "highlight  高亮色", card.highlight_color), ("karaoke_text", "other words  其他字", card.color))):
            y = 226 + 96 * k
            b.box(w + 36, y, w + 342, y + 82)
            b.d.rounded_rectangle([2 * v for v in (w + 54, y + 22, w + 76, y + 60)], 8, fill=color)
            b.text(w + 92, y + 10, name, 15, DIM)
            b.text(w + 92, y + 34, f"{got[key]:.2f} : 1", 30, GREEN if got[key] >= 4.5 else ROSE)
        b.text(w + 36, 436, "Both colours, lowest frame, after H.264", 15, DIM)
        b.text(w + 36, 460, "兩種字色都在編碼後量測", 16, DIM)
        b.text(w + 36, 490, "WCAG AA: 4.5", 18, AMBER)
        b.text(w + 36, 524, "word times here: estimated from the script", 14, DIM)
        page = b.pixels()
        page[12:12 + h, 12:12 + w] = f
        frames.append(page)
    save(frames, 6, "demo_karaoke_wcag")


def ball(f: np.ndarray, i: int) -> np.ndarray:
    """A lit ball that moves in front of the picture."""
    yy, xx = np.mgrid[0:H, 0:W]
    x, y = W / 2 + 120 * np.sin(i / 7), 600 + 100 * np.cos(i / 9)
    d = np.hypot(xx - x, yy - y)
    lit = np.clip(1 - (d - 92) / 3, 0, 1) * 200 * (1 - 0.5 * np.clip(np.hypot(xx - x + 34, yy - y + 34) / 130, 0, 1)) + 70 * np.exp(-(d / 120) ** 2)
    return np.clip(f.astype(np.float32) + lit[..., None], 0, 255).astype(np.uint8)


def demo_qa_gates(work: Path) -> None:
    """Two films with the same ball and the same card. Left: the background is one still picture and the text has no backing. Right: both done properly."""
    n = 60
    paint = painter(ProceduralSpec(effect="ribbons", dark="#2B4A3A", mid="#7CC79A", light="#F4FFE6", speed=1.6), W, H, 31)
    reports, grays, films = [], [], []
    for name, live in (("bad", False), ("good", True)):
        plain, film = work / f"{name}-plain.mp4", work / f"{name}.mp4"
        with Encoder(plain, W, H, 24) as enc:
            for i in range(n):
                enc.write(ball(paint(0.8 + (i / 24 if live else 0)), i).tobytes())
        tl = Timeline(width=W, height=H, total_frames=n, cuts=[Cut(id="s", first=0, last=n - 1, source=plain)],
                      cards=[Card(text="Follow the light\n跟著光走", first=0, last=n - 1, backing="edge_band", size=0.085)])
        if live:
            assemble(tl, film)
        else:
            layer = CardLayer(tl.cards[0], tl)  # alpha stays 0: the letters without the backing that assemble() would solve
            with Encoder(film, W, H, 24) as enc:
                for i, f in enumerate(decode(plain, W, H)):
                    f = f.copy()
                    layer.draw(f, i)
                    enc.write(f.tobytes())
        gray = np.stack(list(decode(film, *vqa_gate.SMALL, gray=True)))
        frozen = vqa_gate.detect_frozen_background(gray, 24)
        kept = structure_gate.run_gate(film, structure_gate.StructurePolicy(min_shots=1), tl)
        reports.append({"frozen": frozen, "static": vqa_gate.static_runs(gray, 24, 0.6), "contrast": kept["contrast"]["bottom"], "hook": kept["hook"]["density"]})
        grays.append(gray)
        films.append(list(decode(film, 270, 480)))
    bad, good = reports
    if not bad["frozen"] or bad["static"] or bad["contrast"] >= 4.5 or good["frozen"] or good["static"] or good["contrast"] < 4.5:
        raise RuntimeError(f"the samples do not show what they should: {reports}")
    least = structure_gate.StructurePolicy().min_hook_density
    frames, tiles = [], [vqa_gate.background_tiles(g[0]) for g in grays]
    for i in range(0, n, 3):
        b = Board(760, 640)
        for k, (x, r, title) in enumerate(((12, bad, "Still background  背景是靜止圖"), (478, good, "Live background  背景真的在動"))):
            b.text(x + 135, 24, title, 16, ROSE if k == 0 else GREEN, "mm")
            change = vqa_gate.background_change(grays[k][i], grays[k][0], tiles[k], 0.8)
            b.text(x, 530, "border that changed  外框變化", 14, DIM)
            b.text(x + 270, 528, f"{change:.0%}", 17, INK, "ra")
            b.box(x, 554, x + 270, 568, radius=6, line=1)
            if change > 0.02:
                b.d.rounded_rectangle([2 * v for v in (x, 554, x + 270 * change, 568)], 10, fill=ROSE if k == 0 else GREEN)
            verdict = "FAIL" if r["frozen"] or r["contrast"] < 4.5 or r["hook"] < least else "PASS"
            b.d.rounded_rectangle([2 * v for v in (x, 582, x + 270, 626)], 16, fill=ROSE if verdict == "FAIL" else GREEN)
            b.text(x + 135, 604, verdict, 24, BG, "mm")
        rows = (("Frozen background", "凍結背景", *(f"{r['frozen'][0][1] - r['frozen'][0][0] + 1} frames" if r["frozen"] else "none" for r in reports), bad["frozen"]),
                ("Text contrast", "字卡對比 4.5", f"{bad['contrast']:.2f}", f"{good['contrast']:.2f}", True),
                ("Plain static check", "一般靜止檢查", "none", "none", False),
                ("Hook that moves", f"開場有動 {least:.0%}", f"{bad['hook']:.0%}", f"{good['hook']:.0%}", bad["hook"] < least))
        for j, (en, zh, left, right, fails) in enumerate(rows):
            y = 44 + 120 * j
            b.box(292, y, 468, y + 110)
            b.text(380, y + 20, en, 15, INK, "mm")
            b.text(380, y + 42, zh, 14, DIM, "mm")
            b.text(306, y + 74, left, 18, ROSE if fails else GREEN, "lm")
            b.text(454, y + 74, right, 18, GREEN, "rm")
        page = b.pixels()
        for x, film in zip((12, 478), films):
            page[40:520, x:x + 270] = film[i]
        frames.append(page)
    save(frames, 8, "demo_qa_gates")


def main(argv=None) -> int:
    made = {f.__name__: f for f in (demo_3d_card, demo_karaoke_wcag, demo_qa_gates)}
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=made)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        for name, f in made.items():
            if a.only in (None, name):
                f(Path(t))
    for p in sorted(OUT.glob("*.gif")):
        print(f"{p.stat().st_size / 1024:8.0f} KB  {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
