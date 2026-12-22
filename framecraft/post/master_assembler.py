"""Frame-exact assembly with safe-area cards whose contrast is measured line by line on the real picture.

Every master frame comes from exactly one source frame: cuts must cover the timeline without gaps, overlaps, retiming or looping.
A card gets the weakest soft backing that keeps every window of every line at 5.2 or better in every frame it covers,
so that the encoded film stays at WCAG 4.5 or better.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field, model_validator

from framecraft.backends.base import SHA256, Strict
from framecraft.backends.threejs_fx import HEX, SafeArea, rgb
from framecraft.media import Encoder, contrast, decode, luminance, probe, sha256_file

MIN_CONTRAST = 4.5  # on the finished film
TARGET_CONTRAST = 5.2  # before encoding: yuv420p H.264 costs small text about 0.2 to 0.5, thin strokes up to 0.7
FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "C:/Windows/Fonts/msjhbd.ttc", "/System/Library/Fonts/PingFang.ttc")


class Cut(Strict):
    id: str
    first: int = Field(ge=0)  # master frames, inclusive
    last: int = Field(ge=0)
    source: Path
    trim: int = Field(default=0, ge=0)  # first source frame used
    sha256: str | None = Field(default=None, pattern=SHA256)

    @property
    def frames(self) -> int:
        return self.last - self.first + 1


class Card(Strict):
    text: str = Field(min_length=1)
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    position: Literal["top", "center", "bottom"] = "bottom"
    size: float = Field(default=0.06, ge=0.03, le=0.2)  # share of the short side
    color: str = Field(default="#FFFFFF", pattern=HEX)


class Timeline(Strict):
    width: int = Field(default=1080, ge=16, multiple_of=2)
    height: int = Field(default=1920, ge=16, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    total_frames: int = Field(ge=1)
    cuts: tuple[Cut, ...] = Field(min_length=1)
    cards: tuple[Card, ...] = ()
    safe_area: SafeArea = SafeArea()
    audio: Path | None = None

    @model_validator(mode="after")
    def _conserve(self):
        at = 0
        for c in self.cuts:
            if c.first != at or c.last < c.first:
                raise ValueError(f"cut {c.id} covers {c.first}..{c.last}, expected to start at {at}")
            at = c.last + 1
        if at != self.total_frames:
            raise ValueError(f"cuts cover {at} frames, timeline declares {self.total_frames}")
        for i, a in enumerate(self.cards):
            if not a.first <= a.last < self.total_frames:
                raise ValueError(f"card {a.text!r} is outside the film")
            if any(b.position == a.position and a.first <= b.last and b.first <= a.last for b in self.cards[i + 1:]):
                raise ValueError(f"card {a.text!r} overlaps another card at {a.position}")
        return self

    def source_errors(self) -> list[str]:
        """Checks that need the files: presence, hash, frame rate, enough frames, no frame used twice."""
        out, used, facts = [], {}, {}
        for c in self.cuts:
            if not c.source.is_file():
                out.append(f"{c.id}: missing {c.source.name}")
                continue
            if c.sha256 and sha256_file(c.source) != c.sha256:
                out.append(f"{c.id}: hash mismatch {c.source.name}")
            if c.source not in facts:
                facts[c.source] = probe(c.source)
            info = facts[c.source]
            if info["fps"] != f"{self.fps}/1":
                out.append(f"{c.id}: source runs at {info['fps']}, timeline at {self.fps}")
            if c.trim + c.frames > info["frames"]:
                out.append(f"{c.id}: needs source frames {c.trim}..{c.trim + c.frames - 1}, file has {info['frames']}")
            span = range(c.trim, c.trim + c.frames)
            out += [f"{c.id}: replays frames of {i}" for i, s in used.get(c.source, []) if s.start < span.stop and span.start < s.stop]
            used.setdefault(c.source, []).append((c.id, span))
        if self.audio and not self.audio.is_file():
            out.append(f"missing audio {self.audio.name}")
        return out


def find_font() -> str:
    for f in (os.environ.get("FRAMECRAFT_FONT"), *FONTS):
        if f and Path(f).is_file():
            return f
    raise FileNotFoundError("no CJK font found; set FRAMECRAFT_FONT")


def wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    """Greedy wrap: breaks at spaces and between CJK characters."""
    lines = []
    for para in text.split("\n"):
        line = ""
        for token in re.findall(r"[\x21-\x7e]+|.", para):
            if line and font.getlength(line + token) > width:
                lines.append(line.rstrip())
                line = ""
            if line or token != " ":
                line += token
        lines.append(line.rstrip())
    return [x for x in lines if x]


class CardLayer:
    """One card, rasterised once. text and backing are 0..1 coverage maps inside the crop box."""

    def __init__(self, card: Card, tl: Timeline, font_path: str):
        w, h, sa = tl.width, tl.height, tl.safe_area
        x0, x1 = round(sa.left * w), round((1 - sa.right) * w)
        y0, y1 = round(sa.top * h), round((1 - sa.bottom) * h)
        size = round(card.size * min(w, h))
        font = ImageFont.truetype(font_path, size)
        missing = bytes(font.getmask("\U0010fffe"))
        if bad := [c for c in card.text if not c.isspace() and bytes(font.getmask(c)) == missing]:
            raise ValueError(f"font has no glyph for {bad}")
        pad, lh = round(size * 0.4), round(size * 1.6)
        lines = wrap(card.text, font, x1 - x0 - 2 * pad)
        wide, tall = max(font.getlength(x) for x in lines) + 2 * pad, lh * len(lines) + 2 * (pad // 2)
        if wide > x1 - x0 or tall > y1 - y0:
            raise ValueError(f"card {card.text!r} does not fit the safe area")
        top = y0 if card.position == "top" else (y0 + y1 - tall) // 2 if card.position == "center" else y1 - tall
        self.card, self.color = card, np.array(rgb(card.color), np.float64)
        self.under = 0.0 if luminance(self.color) > 0.18 else 255.0
        self.box = (x0, y0, x1, y1)
        image = Image.new("L", (w, h))
        d = ImageDraw.Draw(image)
        back = np.zeros((h, w), np.float32)
        self.lines: list[tuple[int, int, int, int]] = []
        cx = (x0 + x1) / 2
        for i, line in enumerate(lines):
            cy = top + pad // 2 + (i + 0.5) * lh
            d.text((cx, cy), line, font=font, fill=255, anchor="mm")
            l, t, r, b = (round(v) for v in d.textbbox((cx, cy), line, font=font, anchor="mm"))
            self.lines.append((max(l, 0), max(t, 0), min(r, w), min(b, h)))
            back[max(t - pad // 2, 0):b + pad // 2, max(l - pad // 2, 0):r + pad // 2] = 1
        # Blur outwards only: the core stays solid, so contrast is the same under every glyph.
        soft = cv2.GaussianBlur(back, (0, 0), size * 0.22)
        self.backing = np.maximum(back, np.clip(soft * 1.6, 0, 1))
        self.text = np.asarray(image, np.float32) / 255
        ys, xs = np.nonzero((self.backing > 0.004) | (self.text > 0))
        self.crop = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
        self.window = size  # about one character
        self.rim = max(1, size // 7)  # solid backing around the glyphs that is measured too
        self.alpha = 0.0

    def worst(self, frame_bgr: np.ndarray, alpha: float) -> float:
        """Lowest contrast of any character-wide window of any line. Uses the 5% of the background closest to the text colour."""
        text = luminance(self.color)
        low = np.inf
        for x0, y0, x1, y1 in self.lines:
            x0, y0, x1, y1 = max(x0 - self.rim, 0), max(y0 - self.rim, 0), x1 + self.rim, y1 + self.rim
            bg = np.rint(frame_bgr[y0:y1, x0:x1, ::-1] * (1 - alpha) + self.under * alpha)
            lum = luminance(bg)
            for x in range(0, max(1, x1 - x0 - self.window // 2), max(1, self.window // 2)):
                part = lum[:, x:x + self.window]
                low = min(low, float(contrast(text, np.percentile(part, 95 if self.under == 0 else 5))))
        return low

    def solve(self, frames) -> float:
        """Raise alpha until all frames pass. One value for the whole card, so the backing never flickers. Returns the final contrast."""
        kept = list(frames)
        for step in range(21):
            a = step * 0.05
            low = min(self.worst(f, a) for f in kept)
            if low >= TARGET_CONTRAST:
                self.alpha = a
                return low
        raise ValueError(f"card {self.card.text!r} cannot reach contrast {TARGET_CONTRAST} with color {self.card.color}")

    def draw(self, frame: np.ndarray) -> None:
        part = frame[self.crop].astype(np.float32)
        a = (self.backing[self.crop] * self.alpha)[..., None]
        t = self.text[self.crop][..., None]
        part = part * (1 - a) + self.under * a
        frame[self.crop] = np.rint(part * (1 - t) + self.color[::-1].astype(np.float32) * t)


def _frames(tl: Timeline, first: int = 0, last: int | None = None):
    """Yield (master index, BGR frame) for an inclusive range."""
    last = tl.total_frames - 1 if last is None else last
    for c in tl.cuts:
        a, b = max(c.first, first), min(c.last, last)
        if a > b:
            continue
        n = 0
        for f in decode(c.source, tl.width, tl.height, start=c.trim + a - c.first, count=b - a + 1, fit="cover"):
            yield a + n, f
            n += 1
        if n != b - a + 1:
            raise RuntimeError(f"{c.id}: decoded {n} frames, expected {b - a + 1}")


def assemble(tl: Timeline, out, font: str | None = None) -> dict:
    """Render the master and return a report. Raises instead of writing a film that breaks a rule."""
    if errors := tl.source_errors():
        raise ValueError("; ".join(errors))
    layers, report = [], []
    for card in tl.cards:
        layer = CardLayer(card, tl, font or find_font())
        # shortcut: holds the card's frames in memory (about 6 MB each at 1080x1920); stream them if cards ever run for minutes
        low = layer.solve(f for _, f in _frames(tl, card.first, card.last))
        layers.append(layer)
        report.append({"text": card.text, "contrast": round(low, 2), "backing": round(layer.alpha, 2)})
    with Encoder(out, tl.width, tl.height, tl.fps, audio=tl.audio, frames=tl.total_frames) as enc:
        for i, f in _frames(tl):
            active = [x for x in layers if x.card.first <= i <= x.card.last]
            if active:
                f = f.copy()
                for x in active:
                    x.draw(f)
            enc.write(f.tobytes())
    if (got := probe(out)["frames"]) != tl.total_frames:
        Path(out).unlink()
        raise RuntimeError(f"master has {got} frames, expected {tl.total_frames}")
    return {"frames": tl.total_frames, "cards": report, "sha256": sha256_file(out)}
