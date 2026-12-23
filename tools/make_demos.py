"""Render the pictures in docs/demos/ with the code of this repository, on the CPU and without a network.

  python tools/make_demos.py [--only NAME]      NAME: architecture, shader, typography, vqa or publish

Numbers on the pictures are read from gate results and check reports of films made in the same run. The first panel of the shader demo
needs Chromium (playwright); all others need FFmpeg only.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from privacy_scan import scan_blob  # noqa: E402

from framecraft.backends import JobSpec  # noqa: E402
from framecraft.backends.procedural import ProceduralBackend, ProceduralSpec, painter  # noqa: E402
from framecraft.media import Encoder, decode, run, tool  # noqa: E402
from framecraft.pipeline.autopilot import DEMO, Autopilot, Brief  # noqa: E402
from framecraft.post import audio_master  # noqa: E402
from framecraft.post.master_assembler import Card, Cut, Timeline, assemble, find_font  # noqa: E402
from framecraft.publish import PLATFORMS  # noqa: E402
from framecraft.qa import structure_gate, visual_report, vqa_gate  # noqa: E402

OUT = ROOT / "docs" / "demos"
BG, PANEL, INK, DIM, LINE = "#0C1117", "#151C25", "#F1F5F9", "#9AA8B8", "#2F3D4D"
GREEN, BLUE, AMBER, ROSE = "#3DD6A3", "#5CB8FF", "#FFC857", "#FF7FA5"
TEAL = {"dark": "#04202B", "mid": "#0E7C86", "light": "#D6FFF2"}
WARM = {"dark": "#140A1F", "mid": "#B0305C", "light": "#FFC58A"}
COOL = {"dark": "#071018", "mid": "#2F6FED", "light": "#B8E1FF"}


class Board:
    """Drawing at twice the size, so shapes have smooth edges after the final reduction."""

    def __init__(self, width: int, height: int):
        self.size, self.im = (width, height), Image.new("RGB", (2 * width, 2 * height), BG)
        self.d, self.path = ImageDraw.Draw(self.im), find_font()

    def text(self, x, y, text, size, fill=INK, anchor="la"):
        self.d.text((2 * x, 2 * y), text, font=ImageFont.truetype(self.path, 2 * size), fill=fill, anchor=anchor)

    def width(self, text, size) -> float:
        return ImageFont.truetype(self.path, 2 * size).getlength(text) / 2

    def box(self, x0, y0, x1, y1, fill=PANEL, outline=LINE, radius=14, line=1.5):
        self.d.rounded_rectangle([2 * v for v in (x0, y0, x1, y1)], 2 * radius, fill=fill, outline=outline, width=round(2 * line))

    def arrow(self, *points, fill=DIM):
        p = [(2 * x, 2 * y) for x, y in points]
        self.d.line(p, fill=fill, width=4, joint="curve")
        (x0, y0), (x1, y1) = p[-2:]
        dx, dy = np.sign(x1 - x0), np.sign(y1 - y0)
        self.d.polygon([(x1 + 4 * dx, y1 + 4 * dy), (x1 - 14 * dx - 9 * dy, y1 - 14 * dy - 9 * dx), (x1 - 14 * dx + 9 * dy, y1 - 14 * dy + 9 * dx)], fill=fill)

    def pixels(self) -> np.ndarray:
        return np.asarray(self.im.resize(self.size, Image.LANCZOS))[..., ::-1].copy()


def png(name: str, bgr: np.ndarray) -> None:
    """256 colours: the pages are flat drawings, and the files stay small. Fewer when the bytes would trip the privacy scan, see gif()."""
    for n in range(256, 240, -1):
        Image.fromarray(bgr[..., ::-1]).quantize(n, dither=Image.Dither.FLOYDSTEINBERG).save(OUT / name, optimize=True)
        if not scan_blob(name, (OUT / name).read_bytes(), frozenset()):
            return
    raise RuntimeError(f"{name} does not pass the privacy scan")


def gif(frames: list[np.ndarray], fps: int, out: Path, colors: int = 128) -> None:
    h, w = frames[0].shape[:2]
    with tempfile.TemporaryDirectory() as t:
        raw = Path(t) / "raw"
        raw.write_bytes(b"".join(f.tobytes() for f in frames))
        # Compressed pixels can look like an e-mail address by chance. Another palette size gives other bytes, so the privacy scan stays strict.
        for n in range(colors, colors - 16, -1):
            look = f"split[a][b];[a]palettegen=max_colors={n}:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
            run([tool("ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", str(raw), "-filter_complex", look,
                 "-map_metadata", "-1", str(out)])
            if not scan_blob(out.name, out.read_bytes(), frozenset()):
                return
    raise RuntimeError(f"{out.name} does not pass the privacy scan")


def architecture(work: Path) -> None:
    b = Board(1600, 900)
    b.text(60, 44, "FrameCraft: from a brief to an upload package", 36)
    b.text(60, 96, "從企劃到發布包，八個階段，一個指令    framecraft autopilot BRIEF.json", 20, DIM)
    stages = (("1", "Storyboard", "分鏡與 A/B 鉤子", "one hook, or two to test", BLUE), ("2", "Schedule", "排程與預算", "critical path, credit budget", BLUE),
              ("3", "Engines", "引擎路由", "first engine that accepts the job", BLUE), ("4", "Look", "視覺與字卡", "text motion, backings, transitions", BLUE),
              ("5", "Sound", "聲音母帶", "LUFS and dBTP after AAC", AMBER), ("6", "Quality gates", "品質硬閘", "frozen background, WCAG, mono", GREEN),
              ("7", "Rules", "規則與紅隊", "your YAML rules, attack variants", GREEN), ("8", "Publish", "發布包", "dry run until you approve", ROSE))
    left, wide, tall, gap = 60, 340, 150, 40
    for i, (n, name, zh, what, tone) in enumerate(stages):
        x, y = left + (i % 4) * (wide + gap), 150 if i < 4 else 600
        b.box(x, y, x + wide, y + tall)
        b.d.rounded_rectangle((2 * x, 2 * (y + 18), 2 * x + 10, 2 * (y + tall - 18)), 5, fill=tone)
        b.text(x + 24, y + 18, n, 26, tone)
        b.text(x + 54, y + 18, name, 26)
        b.text(x + 24, y + 64, zh, 20)
        b.text(x + 24, y + 104, what, 17, DIM)
        if i % 4 < 3:
            b.arrow((x + wide + 6, y + tall / 2), (x + wide + gap - 8, y + tall / 2))
    b.box(60, 350, 1480, 550, fill="#10161E")
    b.text(84, 366, "Stage 3 picks an engine for every shot", 20)
    b.text(1456, 368, "一份工作規格，雲端與本機互換", 18, DIM, "ra")
    groups = (("Cloud", "雲端", ("Flow", "Colab", "ComfyUI remote"), BLUE), ("This machine", "本機", ("ComfyUI", "Diffusers", "Blender"), AMBER),
              ("Code, CPU only", "程式化", ("Three.js / GLSL", "Procedural", "Manim", "Remotion*"), GREEN))
    x = 84
    for (name, zh, items, tone), w in zip(groups, (430, 370, 600)):
        b.text(x, 408, f"{name}  {zh}", 18, tone)
        at = x
        for item in items:
            size = b.width(item, 18) + 28
            b.box(at, 440, at + size, 482, fill="#1C2631", outline=tone, radius=10)
            b.text(at + size / 2, 461, item, 18, anchor="mm")
            at += size + 10
        x += w + 20
    b.text(84, 506, "* Remotion ships as a template with its own licence; the router does not call it.", 16, DIM)
    b.arrow((990, 306), (990, 342), fill=BLUE)
    b.arrow((1510, 306), (1510, 575), (230, 575), (230, 592))
    b.text(60, 790, "Any stage that does not pass stops the run. A film that failed a gate is not packaged and not sent.", 20)
    b.text(60, 824, "任何一關沒過就停。沒過閘的影片不會打包，也不會送出。", 20, DIM)
    b.text(1540, 860, "Views and watch time are never promised: UNVERIFIED", 16, AMBER, "ra")
    png("demo_pipeline_architecture.png", b.pixels())


def shader(work: Path) -> None:
    w, h, n, fps = 180, 320, 20, 10
    panels = [("GLSL in Three.js", "threejs", None)]
    from framecraft.backends.threejs_fx import ThreeJsBackend
    job = JobSpec(id="glsl", project="demo", kind="fx", width=1080, height=1920, fps=fps, num_frames=n, seed=7,
                  params={"subject": {"shape": "torus", "color": "#C9D2D6", "metalness": 0.5}, "effects": {"caustics": 1.3, "volumetric": 1.0, "particles": 320, "glow": 1.4}})
    clips = [list(decode(ThreeJsBackend(work).submit(job).outputs[0], w, h))]
    for name, effect, colors, speed in (("Nebula", "nebula", {}, 2.0), ("Caustics", "caustics", TEAL, 0.8), ("Light ribbons", "ribbons", WARM, 1.0)):
        paint = painter(ProceduralSpec(effect=effect, speed=speed, **colors), 2 * w, 2 * h, 20)
        clips.append([cv2.resize(paint(i / fps), (w, h), interpolation=cv2.INTER_AREA) for i in range(n)])
        panels.append((name, "procedural", effect))
    b = Board(4 * w + 5 * 12, h + 76)
    for i, (name, engine, _) in enumerate(panels):
        x = 12 + i * (w + 12)
        b.text(x, h + 22, name, 18)
        b.text(x, h + 47, f"engine: {engine}", 14, GREEN if i == 0 else BLUE)
    base = b.pixels()
    frames = []
    for k in range(n):
        f = base.copy()
        for i, c in enumerate(clips):
            f[12:12 + h, 12 + i * (w + 12):12 + i * (w + 12) + w] = c[k]
        frames.append(f)
    gif(frames, fps, OUT / "demo_skill_glsl_shader.gif", 72)


def clip(work: Path, name: str, effect: str, frames: int, seed: int, w: int = 720, h: int = 1280, **kw) -> Path:
    job = JobSpec(id=name, project="demo", kind="fx", width=w, height=h, fps=24, num_frames=frames, seed=seed, params={"effect": effect, **kw})
    return ProceduralBackend(work).submit(job).outputs[0]


def typography(work: Path) -> None:
    films = [clip(work, "ty-1", "ribbons", 40, 9, **WARM), clip(work, "ty-2", "nebula", 40, 22, speed=2), clip(work, "ty-3", "caustics", 40, 1, speed=0.7, **TEAL)]
    words = (("Light has a rhythm", "bottom", "edge_band"), ("光有自己的節奏", "top", "edge_band"), ("Follow the glow", "center", "clean_shadow"))
    cuts = [Cut(id=f"c{i}", first=40 * i, last=40 * i + 39, source=f, enter=("cut", "dip", "punch")[i]) for i, f in enumerate(films)]
    cards = [Card(text=x, first=40 * i + 3, last=40 * i + 37, position=p, backing=s, motion="rise", motion_frames=12, size=0.095) for i, (x, p, s) in enumerate(words)]
    t = Timeline(width=720, height=1280, total_frames=120, cuts=cuts, cards=cards)
    film = work / "type.mp4"
    assemble(t, film)
    got = structure_gate.text_contrast(film, t)
    if min(got.values()) < 5:
        raise RuntimeError(f"contrast {got} is below the 5.0 this demo claims")
    w, h = 288, 512
    frames = []
    for i, f in enumerate(decode(film, w, h)):
        if i % 3:
            continue
        shot = i // 40
        b = Board(w + 380, h + 24)
        b.text(w + 40, 30, "Kinetic text, clean backing", 21)
        b.text(w + 40, 62, "動態字卡與乾淨的漸層襯底", 17, DIM)
        for k, (_, position, style) in enumerate(words):
            y, on = 100 + k * 108, k == shot
            b.box(w + 40, y, w + 356, y + 94, fill="#1B2733" if on else PANEL, outline=GREEN if on else LINE)
            b.text(w + 60, y + 12, style, 20, INK if on else DIM)
            b.text(w + 60, y + 48, f"{position} layer", 15, DIM)
            b.text(w + 336, y + 12, f"{got[position]:.2f}", 32, GREEN if on else DIM, "ra")
            b.text(w + 336, y + 58, "WCAG contrast", 14, DIM, "ra")
        b.text(w + 40, 440, "Lowest value of any frame, measured", 15, DIM)
        b.text(w + 40, 462, "on the encoded H.264 yuv420p film.", 15, DIM)
        b.text(w + 40, 488, "WCAG AA needs 4.5", 15, AMBER)
        page = b.pixels()
        page[12:12 + h, 12:12 + w] = f
        frames.append(page)
    gif(frames, 8, OUT / "demo_skill_kinetic_typography.gif", 64)


def vqa(work: Path) -> None:
    """A film with one real defect: in the second shot a still picture stands in for the background while the subject keeps moving."""
    live, last = clip(work, "q-1", "nebula", 54, 22, speed=2), clip(work, "q-3", "ribbons", 30, 9, **WARM)
    still = painter(ProceduralSpec(effect="ribbons", dark="#0B1A12", mid="#2E8B57", light="#E6FFD0"), 720, 1280, 31)(0.8)
    bad = work / "q-2.mp4"
    with Encoder(bad, 720, 1280, 24) as enc:
        for i in range(42):
            f = still.astype(np.float32)
            x, y = 360 + 110 * np.sin(i / 7), 600 + 90 * np.cos(i / 9)
            yy, xx = np.mgrid[0:1280, 0:720]
            d = np.hypot(xx - x, yy - y)
            f += (np.clip(1 - (d - 92) / 3, 0, 1) * 200 * (1 - 0.5 * np.clip(np.hypot(xx - x + 34, yy - y + 34) / 130, 0, 1)) + 70 * np.exp(-(d / 120) ** 2))[..., None]
            enc.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    starts, total = (0, 54, 96), 126
    audio = work / "q.wav"
    audio_master.master(audio_master.score(starts, total, 24, work / "q0.wav", 3), audio)
    cuts = [Cut(id=f"q{i}", first=a, last=z, source=s) for i, (a, z, s) in enumerate(((0, 53, live), (54, 95, bad), (96, 125, last)))]
    cards = [Card(text="A live sky", first=3, last=51, position="top", backing="edge_band"),
             Card(text="A painted wall", first=57, last=93, position="center", backing="clean_shadow"),
             Card(text="Live again", first=99, last=123, backing="edge_band")]
    t = Timeline(width=720, height=1280, total_frames=total, audio=audio, sync_evidence="by_construction", cuts=cuts, cards=cards)
    film = work / "vqa.mp4"
    assemble(t, film)
    limits = vqa_gate.Thresholds(width=720, height=1280)
    tech, kept = vqa_gate.run_gate(film, limits, None, t), structure_gate.run_gate(film, None, t)
    if len(tech["frozen_background"]) != 1 or tech["static"] or kept["fails"] or len(tech["fails"]) != 1:
        raise RuntimeError(f"the sample should fail on its background only: {tech['fails']} {kept['fails']}")
    visual_report.draw(film, tech, kept, OUT / "demo_skill_vqa_frozen_bg.png", title="Sample film with a frozen background in shot 2", limits=limits)
    page = cv2.imdecode(np.fromfile(OUT / "demo_skill_vqa_frozen_bg.png", np.uint8), cv2.IMREAD_COLOR)
    png("demo_skill_vqa_frozen_bg.png", page)


def publish(work: Path) -> None:
    out = work / "auto"
    r = Autopilot(Brief.model_validate_json(DEMO.read_bytes()), out).run()
    if r["status"] != "HOLD":
        raise RuntimeError(f"the demo did not reach the package: {r['stages'][-1]}")
    b = Board(1600, 900)
    b.text(60, 40, "One film, six platforms, one dry run", 36)
    b.text(60, 92, "一支影片、六個平台，預設只檢查與打包，不送出", 20, DIM)
    b.d.rounded_rectangle((2 * 1330, 2 * 48, 2 * 1540, 2 * 96), 20, outline=AMBER, width=4)
    b.text(1435, 72, "HOLD: nothing sent", 19, AMBER, "mm")
    head = (("Platform", 84), ("Checks", 344), ("Length", 470), ("Text", 610), ("When approved", 800))
    b.box(60, 140, 1120, 780)
    for name, x in head:
        b.text(x, 160, name, 17, DIM)
    for i, row in enumerate(r["stages"][-1]["platforms"]):
        cls, y = PLATFORMS[row["platform"]], 200 + i * 94
        report = json.loads((out / "publish" / row["platform"] / "precheck.json").read_text(encoding="utf-8"))
        checks = report["checks"]
        passed = sum(c["ok"] for c in checks)
        b.d.line((2 * 84, 2 * (y - 6), 2 * 1096, 2 * (y - 6)), fill=LINE, width=2)
        b.text(84, y + 10, cls.title, 21)
        b.text(84, y + 46, row["platform"], 15, DIM)
        b.text(344, y + 14, f"{passed}/{len(checks)}", 24, GREEN if passed == len(checks) else AMBER)
        length = next(c for c in checks if c["check"] == "duration")
        text = next(c for c in checks if c["check"] in ("title", "caption", "post text"))
        b.text(470, y + 10, length["value"], 20)
        b.text(470, y + 44, f"profile {cls.max_s:g} s", 15, DIM)
        b.text(610, y + 10, f"{text['value']} of {text['limit'].split()[0]}", 20)
        b.text(610, y + 44, text["check"], 15, DIM)
        b.text(800, y + 10, "official API, token needed" if cls.env else "upload the package by hand", 19, BLUE if cls.env else INK)
        b.text(800, y + 44, cls.env[0] if cls.env else "creator studio of the platform", 15, DIM)
    b.box(1150, 140, 1540, 780)
    b.text(1174, 160, "Upload package  發布包", 20)
    cover = cv2.imdecode(np.fromfile(out / "publish/cover.jpg", np.uint8), cv2.IMREAD_COLOR)
    tree = ("publish/", "  video.mp4", "  cover.jpg", "  manifest.json", "  tiktok/", "    post.json", "    post.md", "    precheck.json", "  one folder", "  per platform")
    for i, line in enumerate(tree):
        b.text(1174 + 14 * (len(line) - len(line.lstrip())), 208 + i * 27, line.strip(), 17, INK if "/" in line else DIM)
    b.text(1174, 500, "post.md holds the title, tags", 16, DIM)
    b.text(1174, 524, "and time stamps in every", 16, DIM)
    b.text(1174, 548, "language, ready to paste.", 16, DIM)
    b.text(1174, 600, "Guards", 18)
    for i, line in enumerate(("dry run unless --approve-publish", "token from the environment only", "known hosts only, https only",
                              "receipts stop a second post", "asset rights must be declared")):
        b.text(1174, 634 + i * 28, line, 17, GREEN)
    b.text(60, 806, "framecraft publish --video film.mp4 --platforms all --meta meta.json", 20)
    b.text(60, 842, "Limits: platform documents read in December 2026, some set stricter here. They can change. Text limits of package-only platforms only warn.", 16, DIM)
    page = b.pixels()
    page[206:206 + 270, 1370:1370 + 152] = cv2.resize(cover, (152, 270), interpolation=cv2.INTER_AREA)
    png("demo_publish_matrix.png", page)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    made = {f.__name__: f for f in (architecture, shader, typography, vqa, publish)}
    ap.add_argument("--only", choices=made)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        for name, f in made.items():
            if a.only in (None, name):
                f(Path(t))
    for p in sorted(OUT.iterdir()):
        print(f"{p.stat().st_size / 1024:8.0f} KB  {p.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
