"""Frame-exact assembly with safe-area cards whose contrast is measured line by line on the real picture.

Every master frame comes from exactly one source frame: cuts must cover the timeline without gaps, overlaps, retiming or looping.
A card gets the weakest backing that keeps every window of every line at 5.2 or better in every frame it covers,
so that the encoded film stays at WCAG 4.5 or better. Backings: box (soft plate behind each line), edge_band (film gradient from the
frame edge, no visible box) and clean_shadow (glow that follows the letters).

A card with mode "karaoke" shows the captions of a words.json, one after the other, and gives the word that is spoken a second colour. Both colours
have to reach the contrast.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field, model_validator

from framecraft.audio.words import Word, Words, glue, join
from framecraft.backends.base import SHA256, Quiet, Strict, Versioned
from framecraft.backends.threejs_fx import HEX, SafeArea, rgb
from framecraft.media import Encoder, contrast, decode, luminance, probe, sha256_file

MIN_CONTRAST = 4.5  # on the finished film
TARGET_CONTRAST = 5.2  # before encoding: yuv420p H.264 costs small text about 0.2 to 0.5, thin strokes up to 0.7
FONTS = ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "C:/Windows/Fonts/msjhbd.ttc", "C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc",
         "/System/Library/Fonts/Hiragino Sans GB.ttc", "/System/Library/Fonts/STHeiti Medium.ttc")
CJK = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\ua960-\ua97f\uac00-\ud7ff\uf900-\ufaff\uff00-\uffef\U00020000-\U0003ffff]")


class Cut(Strict):
    id: str
    first: int = Field(ge=0)  # master frames, inclusive
    last: int = Field(ge=0)
    source: Path
    trim: int = Field(default=0, ge=0)  # first source frame used
    sha256: str | None = Field(default=None, pattern=SHA256)
    enter: Literal["cut", "punch", "dip"] = "cut"  # punch: settles from a 10% push-in. dip: rises from 45% exposure. Both use own frames only

    camera: Literal["locked", "moving"] = "moving"  # locked: a tripod or slide shot, where a still background is intended

    @property
    def frames(self) -> int:
        return self.last - self.first + 1


class Card(Quiet):
    text: str = ""  # a karaoke card takes its text from words
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    position: Literal["top", "center", "bottom"] = "bottom"
    size: float = Field(default=0.06, ge=0.03, le=0.2)  # share of the short side
    color: str = Field(default="#FFFFFF", pattern=HEX)
    backing: Literal["box", "edge_band", "clean_shadow"] = "box"
    motion: Literal["none", "rise"] = "none"  # rise: moves up and fades in over the first motion_frames, then stands still
    motion_frames: int = Field(default=8, ge=2, le=48)
    mode: Literal["text", "karaoke"] = "text"
    words: Path | None = None  # karaoke: words.json; the captions whose middle lies between first and last are shown
    highlight_color: str = Field(default="#FFC83D", pattern=HEX)  # karaoke: the word that is spoken; all others have color
    NEW: ClassVar[frozenset[str]] = frozenset({"mode", "words", "highlight_color"})

    @model_validator(mode="after")
    def _mode(self):
        if self.mode == "karaoke":
            if not self.words or self.text or self.motion != "none":
                raise ValueError("a karaoke card needs words, and neither text nor motion")
        elif not self.text or self.words:
            raise ValueError("a card needs text; words is for mode karaoke")
        return self

    @property
    def settled(self) -> int:
        """First frame at full opacity. Contrast on the finished film is measured from here to the last frame."""
        return self.first + (self.motion_frames if self.motion == "rise" else 0)


class Timeline(Versioned):
    width: int = Field(default=1080, ge=16, multiple_of=2)
    height: int = Field(default=1920, ge=16, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    total_frames: int = Field(ge=1)
    cuts: tuple[Cut, ...] = Field(min_length=1)
    cards: tuple[Card, ...] = ()
    safe_area: SafeArea = SafeArea()
    audio: Path | None = None      # as long as the film, within 0.1 s
    audio_loop: bool = False       # background music only: repeat it and cut it at the end of the film
    sync_evidence: Literal["measured", "by_construction"] = "measured"  # by_construction: the sound was synthesized from these cuts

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
            if a.settled > a.last:
                raise ValueError(f"card {a.text!r} ends before its motion does")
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
        out += [f"missing words {f.name}" for f in dict.fromkeys(c.words for c in self.cards if c.words) if not f.is_file()]
        return out


def find_font() -> str:
    """A font that covers Chinese, Japanese and Korean."""
    for f in (os.environ.get("FRAMECRAFT_FONT"), *FONTS):
        if f and Path(f).is_file():
            return f
    raise FileNotFoundError("no CJK font found; set FRAMECRAFT_FONT")


def load_font(text: str, size: int, path: str | None = None) -> ImageFont.FreeTypeFont:
    """The CJK font, or the one built into Pillow when there is none and the text does not need it."""
    try:
        return ImageFont.truetype(path or find_font(), size)
    except FileNotFoundError:
        if CJK.search(text):
            raise
        return ImageFont.load_default(size)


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


def wrap_words(words: list[str], font: ImageFont.FreeTypeFont, width: float) -> list[list[int]]:
    """wrap() for words that have to be found again: the indices of every line. Breaks between Latin words and between CJK characters."""
    lines: list[list[int]] = [[]]
    for i in range(len(words)):
        if lines[-1] and font.getlength("".join(words[lines[-1][0]:i + 1]).rstrip()) > width:
            lines.append([])
        lines[-1].append(i)
    return lines


def captions(card: Card, fps: int) -> list[tuple[Card, tuple[Word, ...]]]:
    """What is drawn for a card: the card itself, or for karaoke one card per caption with its words."""
    if card.mode == "text":
        return [(card, ())]
    out = []
    for cue in Words.model_validate_json(card.words.read_bytes()).cues():
        if card.first <= (cue.start_s + cue.end_s) / 2 * fps < card.last + 1:
            first = max(card.first, round(cue.start_s * fps), out[-1][0].last + 1 if out else 0)
            last = min(card.last, max(first, round(cue.end_s * fps) - 1))
            if first <= last:
                out.append((card.model_copy(update={"first": first, "last": last}), cue.words))
    if not out:
        raise ValueError(f"{card.words.name} has no caption between frames {card.first} and {card.last}")
    return out


class CardLayer:
    """One card, rasterised once. text and backing are 0..1 coverage maps inside the crop box. words: the caption of a karaoke card, from captions()."""

    def __init__(self, card: Card, tl: Timeline, font_path: str | None = None, words: tuple[Word, ...] = ()):
        if (card.mode == "karaoke") != bool(words):
            raise ValueError("a karaoke card is drawn caption by caption, see captions()")
        self.words, self.fps = words, tl.fps
        shown = join(w.word for w in words) if words else card.text
        w, h, sa = tl.width, tl.height, tl.safe_area
        x0, x1 = round(sa.left * w), round((1 - sa.right) * w)
        y0, y1 = round(sa.top * h), round((1 - sa.bottom) * h)
        size = round(card.size * min(w, h))
        font = load_font(shown, size, font_path)
        missing = bytes(font.getmask("\U0010fffe"))
        if bad := [c for c in shown if not c.isspace() and bytes(font.getmask(c)) == missing]:
            raise ValueError(f"font has no glyph for {bad}")
        pad, lh = round(size * 0.4), round(size * 1.6)
        if words:
            tokens = glue(w.word for w in words)
            rows = wrap_words(tokens, font, x1 - x0 - 2 * pad)
            lines = ["".join(tokens[i] for i in row).strip() for row in rows]
        else:
            lines = wrap(card.text, font, x1 - x0 - 2 * pad)
        wide, tall = max(font.getlength(x) for x in lines) + 2 * pad, lh * len(lines) + 2 * (pad // 2)
        if wide > x1 - x0 or tall > y1 - y0:
            raise ValueError(f"card {shown!r} does not fit the safe area")
        top = y0 if card.position == "top" else (y0 + y1 - tall) // 2 if card.position == "center" else y1 - tall
        self.card, self.shown, self.color = card, shown, np.array(rgb(card.color), np.float64)
        self.colors = [self.color, *([np.array(rgb(card.highlight_color), np.float64)] if words else [])]
        self.spots: list[tuple[slice, slice]] = [(slice(0), slice(0))] * len(words)  # where each word stands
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
            if words:
                edges = [round(cx - font.getlength(line) / 2 + font.getlength("".join(tokens[rows[i][0]:k]).lstrip())) for k in rows[i]] + [w]
                edges[0] = 0
                for k, a, z in zip(rows[i], edges, edges[1:]):
                    self.spots[k] = (slice(max(round(cy - lh / 2), 0), round(cy + lh / 2)), slice(a, z))
        self.text = np.asarray(image, np.float32) / 255
        self.window = size  # about one character
        self.rim = max(1, size // 7)  # solid backing around the glyphs that is measured too
        near = max(1, size // 20)  # the blurred glyph edge belongs to neither text nor background
        # Pixels that count as text background, for the solver here and for the gate on the finished film alike.
        self.zone = cv2.dilate((self.text > 0).astype(np.uint8), np.ones((2 * near + 1,) * 2, np.uint8)) == 0
        # Every style fades outwards only: the core stays solid, so contrast is the same under every glyph.
        if card.backing == "box":
            self.backing = np.maximum(back, np.clip(cv2.GaussianBlur(back, (0, 0), size * 0.22) * 1.6, 0, 1))
        elif card.backing == "edge_band":
            self.backing = self._band(card.position, min(b[1] for b in self.lines) - pad, max(b[3] for b in self.lines) + pad, size * 3.2, w, h)
        else:
            def grown(r):
                return cv2.dilate((self.text > 0).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
            self.zone &= grown(self.rim) > 0
            self.backing = np.maximum(grown(self.rim + 2), np.clip(cv2.GaussianBlur(grown(2 * self.rim), (0, 0), size * 0.3) * 1.15, 0, 1))
        self.shift = round(size * 0.6) if card.motion == "rise" else 0
        ys, xs = np.nonzero((self.backing > 0.004) | (self.text > 0))
        self.crop = (slice(ys.min(), min(h, ys.max() + 1 + self.shift)), slice(xs.min(), xs.max() + 1))
        self.alpha = 0.0
        self._still: tuple[np.ndarray, np.ndarray] | None = None
        self._lit: int | None = None  # the word that _still highlights

    def spoken(self, index: int) -> int | None:
        """Which word is heard while this master frame is on screen. None in a pause."""
        at = (index + 0.5) / self.fps
        return next((i for i, w in enumerate(self.words) if w.start_s <= at < w.end_s), None)

    @staticmethod
    def _band(position: str, top: float, bottom: float, ramp: float, w: int, h: int) -> np.ndarray:
        """Full-width gradient. Solid from the text to the frame edge, then an eased fade into the picture; a center band fades both ways."""
        y = np.arange(h, dtype=np.float32)
        above = np.clip((y - (top - ramp)) / ramp, 0, 1) if position != "top" else np.ones(h, np.float32)
        below = np.clip((bottom + ramp - y) / ramp, 0, 1) if position != "bottom" else np.ones(h, np.float32)
        t = np.minimum(above, below)
        return np.repeat((t * t * (3 - 2 * t))[:, None], w, axis=1).astype(np.float32)

    def worst(self, frame_bgr: np.ndarray, alpha: float) -> float:
        """Lowest contrast of any character-wide window of any line. Ignores the 2% of the background closest to the text
        colour; the gate on the film ignores 5%, so a small bright spot cannot pass here and fail there. Karaoke: the worse of both colours."""
        texts = [luminance(c) for c in self.colors]
        low = np.inf
        for x0, y0, x1, y1 in self.lines:
            x0, y0, x1, y1 = max(x0 - self.rim, 0), max(y0 - self.rim, 0), x1 + self.rim, y1 + self.rim
            bg = np.rint(frame_bgr[y0:y1, x0:x1, ::-1] * (1 - alpha) + self.under * alpha).astype(np.uint8)
            lum = luminance(bg)
            zone = self.zone[y0:y1, x0:x1]
            for x in range(0, max(1, x1 - x0 - self.window // 2), max(1, self.window // 2)):
                part = lum[:, x:x + self.window][zone[:, x:x + self.window]]
                if part.size:
                    ground = np.percentile(part, 98 if self.under == 0 else 2)
                    low = min(low, *(float(contrast(t, ground)) for t in texts))
        return low

    def solve(self, frames) -> float:
        """Raise alpha until all frames pass. One value for the whole card, so the backing never flickers. Returns the final contrast.

        frames: a list, or a function that starts the frames anew. They are read twice, one at a time, so memory does not grow with the card."""
        again, step = frames if callable(frames) else lambda: frames, 0
        for f in again():  # a frame that passes keeps passing with more backing, so each frame starts where the last one ended
            while self.worst(f, step * 0.05) < TARGET_CONTRAST:
                step += 1
                if step > 20:
                    also = f" and highlight {self.card.highlight_color}" if self.words else ""
                    raise ValueError(f"card {self.shown!r} cannot reach contrast {TARGET_CONTRAST} with color {self.card.color}{also}")
        self.alpha, self._still = step * 0.05, None
        return min(self.worst(f, self.alpha) for f in again())

    def draw(self, frame: np.ndarray, index: int | None = None) -> None:
        """index: master frame, for the entry motion and the spoken word. None draws the settled card."""
        lit = self.spoken(index) if self.words and index is not None else None
        if lit != self._lit:
            self._lit, self._still = lit, None
        if index is None or index >= self.card.settled:
            self._still = self._still or self._mix(1.0)
            keep, add = self._still
        else:
            keep, add = self._mix(1 - (1 - (index - self.card.first + 1) / (self.card.motion_frames + 1)) ** 3)
        frame[self.crop] = np.rint(cv2.add(cv2.multiply(frame[self.crop].astype(np.float32), keep), add))

    def _mix(self, ease: float) -> tuple[np.ndarray, np.ndarray]:
        """Backing and text as one picture * keep + add. ease: 0 before the entry motion, 1 when settled."""
        t = self.text[self.crop]
        if ease < 1:
            down = round(self.shift * (1 - ease))
            t = np.pad(t, ((down, 0), (0, 0)))[:len(t)] * ease
        a = (self.backing[self.crop] * self.alpha * ease)[..., None]
        t = t[..., None]
        keep = np.repeat((1 - a) * (1 - t), 3, axis=2).astype(np.float32)
        ink = self.color[::-1]
        if self._lit is not None:
            ink = np.broadcast_to(ink, (*self.text.shape, 3)).copy()
            ink[self.spots[self._lit]] = self.colors[1][::-1]
            ink = ink[self.crop]
        return keep, (self.under * a * (1 - t) + ink * t).astype(np.float32)


def _enter(frame: np.ndarray, kind: str, n: int) -> np.ndarray:
    """Transition for frame n of a shot. It changes the shot's own frames only, so frame conservation still holds."""
    left = max(0.0, 1 - n / 7) ** 2
    if kind == "cut" or not left:
        return frame
    if kind == "dip":
        return np.rint(frame * (1 - 0.55 * left)).astype(np.uint8)
    h, w = frame.shape[:2]
    return cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.1 * left), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def _frames(tl: Timeline, first: int = 0, last: int | None = None):
    """Yield (master index, BGR frame) for an inclusive range."""
    last = tl.total_frames - 1 if last is None else last
    for c in tl.cuts:
        a, b = max(c.first, first), min(c.last, last)
        if a > b:
            continue
        n = 0
        for f in decode(c.source, tl.width, tl.height, start=c.trim + a - c.first, count=b - a + 1, fit="cover"):
            yield a + n, _enter(f, c.enter, a + n - c.first)
            n += 1
        if n != b - a + 1:
            raise RuntimeError(f"{c.id}: decoded {n} frames, expected {b - a + 1}")


def narrated(tl: Timeline, out, voice: Path | None = None, words: Path | None = None) -> tuple[Timeline, dict]:
    """The timeline with a voice over its audio and karaoke captions. The new sound is written next to the film, as <film>.master.wav."""
    from .audio_master import duck, master  # it imports the gates, which import this module
    change, report = tl.model_dump(), {}
    if voice:
        sound = Path(out).with_suffix(".master.wav")
        mix = sound.with_suffix(".mix.wav")
        try:
            report = {"sound": duck(tl.audio, voice, mix, tl.total_frames / tl.fps, loop=tl.audio_loop) | master(mix, sound, max_peak=-2.0)}
        finally:
            mix.unlink(missing_ok=True)
        change |= {"audio": sound, "audio_loop": False}
    if words:
        change["cards"] = [*change["cards"], {"mode": "karaoke", "words": words, "first": 0, "last": tl.total_frames - 1, "backing": "edge_band"}]
    return Timeline.model_validate(change), report


def assemble(tl: Timeline, out, font: str | None = None) -> dict:
    """Render the master and return a report. Raises instead of writing a film that breaks a rule."""
    if errors := tl.source_errors():
        raise ValueError("; ".join(errors))
    todo, report = [], []  # todo: (card, words, alpha), one per caption
    for card in tl.cards:
        parts, low, alpha, texts = captions(card, tl.fps), math.inf, 0.0, []
        for part, words in parts:
            layer = CardLayer(part, tl, font, words)
            low = min(low, layer.solve(lambda part=part: (f for _, f in _frames(tl, part.first, part.last))))
            alpha = max(alpha, layer.alpha)  # one value for all captions of a card, so the backing does not jump between them
            texts.append(layer.shown)
        todo += [(part, words, alpha) for part, words in parts]
        report.append({"text": " / ".join(texts), "contrast": round(low, 2), "backing": round(alpha, 2), "style": card.backing}
                      | ({"mode": "karaoke", "captions": len(parts)} if card.mode == "karaoke" else {}))
    layers: dict[int, CardLayer] = {}  # only those on screen: every layer holds maps of the whole picture
    with Encoder(out, tl.width, tl.height, tl.fps, audio=tl.audio, frames=tl.total_frames, loop_audio=tl.audio_loop) as enc:
        for i, f in _frames(tl):
            active = [k for k, (part, _, _) in enumerate(todo) if part.first <= i <= part.last]
            for k in [k for k in layers if k not in active]:
                del layers[k]
            if active:
                f = f.copy()
                for k in active:
                    if k not in layers:
                        part, words, alpha = todo[k]
                        layers[k] = CardLayer(part, tl, font, words)
                        layers[k].alpha = alpha
                    layers[k].draw(f, i)
            enc.write(f.tobytes())
    if (got := probe(out)["frames"]) != tl.total_frames:
        Path(out).unlink()
        raise RuntimeError(f"master has {got} frames, expected {tl.total_frames}")
    return {"frames": tl.total_frames, "cards": report, "sha256": sha256_file(out)}
