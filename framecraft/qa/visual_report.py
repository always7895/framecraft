"""One PNG that shows what the gates measured: film strip, motion, frozen background, text contrast and loudness.

Every number on the picture comes from the gate results that are passed in. Nothing is estimated here."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from framecraft.media import decode, write_image
from framecraft.post.master_assembler import MIN_CONTRAST, load_font

from .structure_gate import motion
from .vqa_gate import SMALL, Thresholds

BG, PANEL, INK, DIM, LINE = "#0C1117", "#151C25", "#F1F5F9", "#9AA8B8", "#2A3644"
GOOD, BAD, WARN, BLUE = "#3DD6A3", "#FF6B6B", "#FFC857", "#5CB8FF"


def _panel(d: ImageDraw.ImageDraw, box, title: str, font) -> None:
    d.rounded_rectangle(box, 16, fill=PANEL, outline=LINE, width=2)
    d.text((box[0] + 24, box[1] + 18), title, font=font(24), fill=INK)


def draw(video, vqa: dict, structure: dict | None, out, *, title: str = "", limits: Thresholds | None = None) -> Path:
    """vqa: vqa_gate.run_gate(). structure: structure_gate.run_gate() or None."""
    limits = limits or Thresholds()

    def font(size):
        return load_font(title, size)

    n, fps, tall = vqa["frames"], int(vqa["fps"].split("/")[0]) / int(vqa["fps"].split("/")[1]), vqa["width"] <= vqa["height"]
    small = SMALL if tall else SMALL[::-1]
    count = 9 if tall else 6
    strip, frames, gray = [round(i * (n - 1) / (count - 1)) for i in range(count)], {}, []
    for i, f in enumerate(decode(video, *small)):
        gray.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
        if i in strip:
            frames[i] = f
    change = motion(np.stack(gray))
    im = Image.new("RGB", (1600, 1120), BG)
    d = ImageDraw.Draw(im)
    notes = [*vqa.get("warnings", []), *(structure.get("warnings", []) if structure else [])]
    fails = [*vqa["fails"], *(structure["fails"] if structure else [])]
    d.text((40, 30), title or vqa["video"], font=font(38), fill=INK)
    d.text((40, 84), f"{vqa['width']}x{vqa['height']}   {fps:g} fps   {n} frames   {n / fps:.2f} s", font=font(22), fill=DIM)
    verdict, tone = ("FAIL", BAD) if fails else ("PASS", GOOD)
    d.rounded_rectangle((1400, 34, 1560, 94), 14, outline=tone, width=3)
    d.text((1480, 64), verdict, font=font(30), fill=tone, anchor="mm")

    # film strip
    width, height = (160, 284) if tall else (244, 137)
    gap = (1520 - count * width) / (count - 1)
    for i, k in enumerate(strip):
        x = round(40 + i * (width + gap))
        im.paste(Image.fromarray(cv2.resize(frames[k], (width, height), interpolation=cv2.INTER_AREA)[..., ::-1]), (x, 136))
        d.text((x + 6, 136 + height + 4), f"{k / fps:.1f} s", font=font(16), fill=DIM)

    # motion and frozen background on one time axis
    box = (40, 460, 1560, 740)
    _panel(d, box, "Motion per frame and frozen background", font)
    x0, x1, y0, y1 = 70, 1530, 520, 650
    top = max(float(np.percentile(change, 98)) * 1.2, 1.0)

    def at(i):
        return x0 + (x1 - x0) * i / max(1, n - 1)

    for a, b in [*vqa["frozen_background"], *vqa["static"]]:
        d.rectangle((at(a), y0, at(b), y1), fill="#3A2028")
    for c in np.cumsum(np.array(structure["rhythm"]["lengths_s"]) * fps)[:-1] if structure else []:
        d.line((at(c), y0, at(c), y1), fill=LINE, width=2)
    d.line([(at(i), y1 - (y1 - y0) * min(1, v / top)) for i, v in enumerate(change)][1:], fill=BLUE, width=3)
    d.text((x1, y0 - 30), f"mean gray change, top {top:.1f}", font=font(17), fill=DIM, anchor="ra")
    d.rounded_rectangle((x0, 676, x1, 694), 9, fill="#1F4A40")
    for a, b in vqa["frozen_background"]:
        d.rounded_rectangle((at(a), 676, max(at(b), at(a) + 6), 694), 9, fill=BAD)
    spans = ", ".join(f"{a / fps:.2f} to {(b + 1) / fps:.2f} s" for a, b in vqa["frozen_background"])
    d.text((x0, 702), f"Background frozen: {spans}" if spans else f"Background: no freeze longer than {limits.max_frozen_bg_s:g} s", font=font(20), fill=BAD if spans else GOOD)

    # contrast
    _panel(d, (40, 760, 540, 1080), "Text contrast on the encoded film", font)
    layers = (structure or {}).get("contrast") or {}
    for i, name in enumerate(("top", "center", "bottom")):
        y, v = 826 + i * 74, layers.get(name)
        d.text((64, y), name, font=font(20), fill=DIM)
        d.rounded_rectangle((150, y + 2, 440, y + 26), 8, fill="#202B37")
        if v is None:
            d.text((520, y), "not used", font=font(18), fill=DIM, anchor="ra")
            continue
        d.rounded_rectangle((150, y + 2, 150 + max(16, 290 * min(1, v / 12)), y + 26), 8, fill=GOOD if v >= MIN_CONTRAST else BAD)
        d.text((520, y), f"{v:.2f}", font=font(22), fill=INK, anchor="ra")
    mark = 150 + 290 * MIN_CONTRAST / 12
    d.line((mark, 818, mark, 1008), fill=WARN, width=3)
    d.text((64, 1036), f"Line: WCAG AA {MIN_CONTRAST}. Lowest window of any frame.", font=font(17), fill=DIM)

    # loudness
    _panel(d, (560, 760, 1060, 1080), "Loudness", font)
    if sound := vqa.get("loudness"):
        lo, hi = limits.lufs

        def meter(y, label, v, a, b, ok, unit):
            def px(q):
                return 584 + 452 * (np.clip(q, -30, 0) + 30) / 30
            d.text((584, y), label, font=font(19), fill=DIM)
            d.text((1036, y - 4), f"{v:.1f} {unit}", font=font(23), fill=INK if ok else BAD, anchor="ra")
            d.rounded_rectangle((584, y + 34, 1036, y + 54), 8, fill="#202B37")
            d.rectangle((px(a), y + 34, px(b), y + 54), fill="#1F4A40")
            d.rounded_rectangle((px(v) - 4, y + 28, px(v) + 4, y + 60), 4, fill=GOOD if ok else BAD)

        meter(820, "Integrated", sound["lufs"], lo, hi, lo <= sound["lufs"] <= hi, "LUFS")
        meter(904, "True peak", sound["true_peak"], -30, limits.max_true_peak, sound["true_peak"] <= limits.max_true_peak, "dBTP")
        ok = vqa["mono_loss_lu"] <= limits.max_mono_loss_lu
        d.text((584, 990), "Lost on a mono speaker", font=font(19), fill=DIM)
        d.text((1036, 986), f"{vqa['mono_loss_lu']:.1f} LU", font=font(23), fill=INK if ok else BAD, anchor="ra")
        d.text((584, 1036), "Green zone: the target of this gate.", font=font(17), fill=DIM)
    else:
        d.text((584, 830), "no audio stream", font=font(22), fill=BAD)

    # findings
    _panel(d, (1080, 760, 1560, 1080), "Findings", font)
    y = 814
    for text, color in [(x, BAD) for x in fails] or [("No measured defect.", GOOD), *((x, WARN) for x in notes)]:
        words, line = text.split(" "), ""
        for w in [*words, None]:
            if w is None or font(18).getlength(f"{line} {w}") > 420:
                if y < 1010:
                    d.text((1104, y), line, font=font(18), fill=color)
                y, line = y + 26, w or ""
            else:
                line = f"{line} {w}".strip()
        y += 8
    d.text((1104, 1036), "Views and watch time: UNVERIFIED", font=font(17), fill=WARN)
    write_image(out, np.asarray(im)[..., ::-1])
    return Path(out)
