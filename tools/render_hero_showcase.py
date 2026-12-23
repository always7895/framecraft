"""Render the three films at the top of the README and the picture of the same film with and without the gates.

  python tools/render_hero_showcase.py [--only data_shock | tech_kinetic | podcast_clip | gates]

Each film is made by `framecraft autopilot examples/templates/NAME/brief.json` and has to pass every gate, or nothing is written. Its report.json is
kept next to the GIF. "gates" takes the finished clips of tech_kinetic and edits them twice: once by drawing the text and joining the shots with
no gate at all, with three planted defects, and once through FrameCraft. Both films are measured by the same gates. No other program is shown or meant.
"""
from __future__ import annotations

import argparse
import contextlib
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from make_demos import AMBER, BG, DIM, GREEN, INK, ROOT, ROSE, Board, gif
from privacy_scan import scan_blob

from framecraft.media import Encoder, decode, write_image
from framecraft.pipeline.autopilot import Autopilot, Brief
from framecraft.post.master_assembler import CardLayer, Timeline, _frames, captions
from framecraft.qa import flash_gate, hook_gate, structure_gate

OUT = ROOT / "docs" / "assets"
NAMES = ("data_shock", "tech_kinetic", "podcast_clip")
MAX_BYTES = 1_200_000


def film(name: str, work: Path) -> Path:
    """The folder of a finished run that passed every gate."""
    out = work / name
    r = Autopilot(Brief.model_validate_json((ROOT / f"examples/templates/{name}/brief.json").read_bytes()), out).run()
    if r["status"] != "HOLD" or [s["status"] for s in r["stages"][:-1]] != ["PASS"] * 9:
        raise RuntimeError(f"{name}: {r['stages'][-1]}")
    return out


def small(folder: Path, name: str) -> None:
    """A GIF within the size limit: first with fewer colours, then with a smaller picture."""
    out = OUT / f"hero_{name}.gif"
    for width, height, colors in ((252, 448, 96), (252, 448, 64), (252, 448, 40), (216, 384, 64), (216, 384, 40)):
        frames = [f for i, f in enumerate(decode(folder / "film_A.mp4", width, height)) if i % 3 == 1]  # 8 pictures per second
        with contextlib.suppress(RuntimeError):
            gif(frames, 8, out, colors)
            if out.stat().st_size <= MAX_BYTES:
                print(f"{name}: {width}x{height}, {colors} colours, {out.stat().st_size / 1024:.0f} KB")
                shutil.copyfile(folder / "report.json", OUT / f"hero_{name}.report.json")
                return
    out.unlink(missing_ok=True)
    raise RuntimeError(f"{name}.gif is larger than {MAX_BYTES} bytes")


def careless(tl: Timeline, out: Path) -> None:
    """The same clips and texts, joined the way a script without gates would: eight black frames first, letters without an outline, and a strobe."""
    layers = [(c, CardLayer(c, tl, None, w)) for card in tl.cards for c, w in captions(card, tl.fps)]
    with Encoder(out, tl.width, tl.height, tl.fps) as enc:
        for i, f in _frames(tl):
            f = f.copy()
            if i < 8:
                f[:] = 0
            if 48 <= i < 72 and i // 2 % 2:
                f[:] = np.minimum(f.astype(np.int16) + 170, 255)
            for card, layer in layers:
                if i >= 8 and card.first <= i <= card.last:
                    layer.draw(f, i)  # alpha is 0: nobody solved a backing
            enc.write(f.tobytes())


def gates(folder: Path) -> None:
    tl = Timeline.model_validate_json((folder / "film_A.timeline.json").read_bytes())
    bad, good = folder / "careless.mp4", folder / "film_A.mp4"
    careless(tl, bad)
    rows = []
    for f in (bad, good):
        rows.append({"black": len(hook_gate.run_gate(f, tl)["black"]), "flash": flash_gate.run_gate(f)["most_in_one_second"],
                     "contrast": structure_gate.text_contrast(f, tl)["center"]})
    a, b = rows
    if not (a["black"] and a["flash"] > 3 and a["contrast"] < 4.5) or b["black"] or b["flash"] > 3 or b["contrast"] < 4.5:
        raise RuntimeError(f"the films do not show what they should: {rows}")
    pick, w, h = (4, 20, 58), 180, 320
    page = Board(1200, 840)
    page.text(600, 32, "Same clips, same words, two edits", 26, INK, "mm")
    page.text(600, 64, "同一批畫面與文字，兩種剪法", 17, DIM, "mm")
    sides = ((20, a, "Gates off", "關閉閘門", ROSE), (620, b, "FrameCraft: stopped, then fixed", "FrameCraft 擋下並修好", GREEN))
    for x, r, en, zh, tone in sides:
        page.text(x, 92, en, 21, tone)
        page.text(x + 560, 96, zh, 16, DIM, "ra")
        for k, i in enumerate(pick):
            page.text(x + 190 * k, 456, f"{i / tl.fps:.2f} s", 14, DIM)
        for k, (label, zh_, value, fails) in enumerate((("HOOK_BLACK", "開場黑幀", f"{r['black']} frames", r["black"] > 0),
                                                       ("WCAG 4.5", "字幕對比最低值", f"{r['contrast']:.2f} : 1", r["contrast"] < 4.5),
                                                       ("FLASH_LIMIT", "一秒內閃光次數，上限 3", f"{r['flash']:g}", r["flash"] > 3))):
            y = 490 + 84 * k
            page.box(x, y, x + 560, y + 72)
            page.text(x + 18, y + 12, label, 18)
            page.text(x + 18, y + 40, zh_, 15, DIM)
            page.text(x + 430, y + 36, value, 23, ROSE if fails else GREEN, "rm")
            page.d.rounded_rectangle([2 * v for v in (x + 452, y + 18, x + 542, y + 54)], 14, fill=ROSE if fails else GREEN)
            page.text(x + 497, y + 36, "FAIL" if fails else "PASS", 17, BG, "mm")
    page.text(600, 768, "Defects on the left were planted on purpose. Every number is measured on the encoded film.", 16, AMBER, "mm")
    page.text(600, 796, "左側瑕疵為刻意植入；所有數字都在編碼後的成片上量測。", 15, DIM, "mm")
    im = page.pixels()
    for (x, *_), f in zip(sides, (bad, good)):
        for i, p in enumerate(decode(f, w, h)):
            if i in pick:
                at = x + 190 * pick.index(i)
                im[128:128 + h, at:at + w] = p
    write_image(OUT / "gates_off_vs_on.png", im)
    if scan_blob("gates_off_vs_on.png", (OUT / "gates_off_vs_on.png").read_bytes(), frozenset()):
        raise RuntimeError("the picture does not pass the privacy scan")
    print(f"gates: {rows}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=(*NAMES, "gates"))
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for n in NAMES if a.only in (None, n) or a.only == "gates" and n == "tech_kinetic"]
    with contextlib.chdir(ROOT), tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(3) as pool:
        for name, folder in zip(todo, pool.map(lambda n: film(n, Path(t)), todo)):
            if a.only != "gates":
                small(folder, name)
            if name == "tech_kinetic" and a.only in (None, "gates"):
                gates(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
