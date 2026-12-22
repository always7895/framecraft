"""Scene file run by Manim, not imported by the package. manim_fx copies it next to spec.json and calls `manim render`.

Every animation length is a whole number of frames, so the clip has exactly spec["frames"] frames.
"""
import json
from pathlib import Path

from manim import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Create,
    Dot,
    FadeIn,
    GrowFromEdge,
    LaggedStart,
    Line,
    MathTex,
    Rectangle,
    Scene,
    Text,
    TransformMatchingTex,
    VGroup,
    VMobject,
    Write,
    config,
    linear,
)

SPEC = json.loads(Path(__file__).with_name("spec.json").read_text(encoding="utf-8"))
config.frame_height = 14.0 if SPEC["height"] > SPEC["width"] else 8.0
config.frame_width = config.frame_height * SPEC["width"] / SPEC["height"]
config.background_color = SPEC["background"]
INK, ACCENT = SPEC["ink"], SPEC["accent"]


class DataScene(Scene):
    def construct(self):
        self.safe = config.frame_width * 0.78, config.frame_height * 0.62  # inside the 9:16 interface margins
        left = SPEC["frames"]
        intro, outro = max(1, left // 6), max(1, left // 4)
        title = self.fit(self.text(SPEC["title"], 0.6), self.safe[0]).move_to(UP * config.frame_height * 0.33)
        self.step(intro, FadeIn(title, shift=DOWN * 0.3))
        body = getattr(self, SPEC["kind"])(left - intro - outro)
        everything = VGroup(title, *body)
        self.step(outro, everything.animate(rate_func=linear).scale(1.04))  # keeps the last part moving

    def text(self, value, size):
        kw = {"font": SPEC["font"]} if SPEC["font"] else {}
        t = Text(value, color=INK, **kw)
        return t.scale(size / 0.6)

    @staticmethod
    def fit(m, width, height=None):
        k = min(1, width / m.width, height / m.height if height else 1)
        return m.scale(k)

    def step(self, frames, *animations):
        # Manim emits one frame per 1/fps from 0 up to run_time, exclusive. Half a frame less gives exactly `frames`.
        self.play(*animations, run_time=(frames - 0.5) / SPEC["fps"])

    def split(self, frames, parts):
        return [frames * (i + 1) // parts - frames * i // parts for i in range(parts)]

    def bars(self, frames):
        w, h = self.safe
        values, top = SPEC["values"], max(SPEC["values"])
        slot = w / len(values)
        base = -h / 2
        bars, marks = VGroup(), VGroup()
        for i, (v, label) in enumerate(zip(values, SPEC["labels"])):
            x = -w / 2 + slot * (i + 0.5)
            bar = Rectangle(width=slot * 0.62, height=max(0.02, h * 0.78 * v / top), stroke_width=0, fill_color=ACCENT, fill_opacity=1)
            bar.move_to([x, base, 0], aligned_edge=DOWN)
            bars.add(bar)
            marks.add(self.fit(self.text(f"{v:g}{SPEC['unit']}", 0.45), slot * 0.9).next_to(bar, UP, buff=0.15),
                      self.fit(self.text(label, 0.4), slot * 0.9).next_to([x, base, 0], DOWN, buff=0.2))
        grow, rest = self.split(frames, 2)
        self.step(grow, LaggedStart(*(GrowFromEdge(b, DOWN) for b in bars), lag_ratio=0.2))
        self.step(rest, LaggedStart(*(FadeIn(m, shift=UP * 0.1) for m in marks), lag_ratio=0.1))
        return bars, marks

    def line(self, frames):
        w, h = self.safe
        values = SPEC["values"]
        lo, hi = min(0, *values), max(0, *values)
        points = [[-w / 2 + w * i / (len(values) - 1), -h / 2 + h * 0.8 * (v - lo) / (hi - lo), 0] for i, v in enumerate(values)]
        zero = -h / 2 + h * 0.8 * (0 - lo) / (hi - lo)
        axis = Line([-w / 2, zero, 0], [w / 2, zero, 0], color=INK, stroke_opacity=0.4)
        curve = VMobject(color=ACCENT, stroke_width=8).set_points_as_corners(points)
        slot = w / len(values)
        dots = VGroup(*(Dot(p, color=ACCENT, radius=0.1) for p in points))
        marks = VGroup(*(self.fit(self.text(f"{v:g}{SPEC['unit']}", 0.4), slot * 0.9).next_to(p, UP, buff=0.2) for v, p in zip(values, points)),
                       *(self.fit(self.text(x, 0.36), slot * 0.9).move_to([p[0], -h / 2 - 0.5, 0]) for x, p in zip(SPEC["labels"], points)))
        draw, rest = self.split(frames, 2)
        self.step(draw, Create(axis), Create(curve, rate_func=linear))
        self.step(rest, LaggedStart(*(FadeIn(m) for m in (*dots, *marks)), lag_ratio=0.05))
        return axis, curve, dots, marks

    def steps(self, frames):
        w, h = self.safe
        rows = VGroup()
        for i, label in enumerate(SPEC["labels"], 1):
            number = self.text(str(i), 0.6).set_color(ACCENT)
            rows.add(VGroup(number, self.fit(self.text(label, 0.5), w - number.width - 0.4)).arrange(RIGHT, buff=0.4))
        self.fit(rows.arrange(DOWN, buff=0.6, aligned_edge=LEFT), w, h).move_to([0, -config.frame_height * 0.04, 0])
        for part, row in zip(self.split(frames, len(rows)), rows):
            self.step(part, FadeIn(row, shift=RIGHT * 0.3))
        return rows

    def formula(self, frames):
        """LaTeX steps, each morphing into the next. Needs a LaTeX installation."""
        lines = [self.fit(MathTex(x, color=INK).scale(1.6), self.safe[0]) for x in SPEC["labels"]]
        parts = self.split(frames, len(lines))
        self.step(parts[0], Write(lines[0]))
        for part, a, b in zip(parts[1:], lines, lines[1:]):
            self.step(part, TransformMatchingTex(a, b))
        return [lines[-1]]
