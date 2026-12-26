"""Generate docs/assets/styles_showcase.png on pure CPU using real ReelForge modules.

Renders all 7 core StylePacks (blockbuster 2.39:1, commercial_ad, motion_2d, cgi_3d,
anime_cel, stick_whiteboard, fresh_pastel) through `canvas2d`, `grade`, and `CardLayer`,
annotated with each style's honest `honesty_tier` badge (`native_cpu`, `asset_driven_cpu`,
`animatic_preview`), quantized under 450 KB, and verified with `privacy_scan.scan_blob`.

  python tools/render_styles_demo.py [--out docs/assets/styles_showcase.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from reelforge.backends.canvas2d import Canvas2DSpec, painter  # noqa: E402
from reelforge.backends.threejs_fx import SafeArea  # noqa: E402
from reelforge.post.grade import Look, graded  # noqa: E402
from reelforge.post.master_assembler import Card, CardLayer, Cut, Timeline, find_font  # noqa: E402
from reelforge.styles import STYLE_PACKS, get_style  # noqa: E402

CORE_STYLES = (
    "blockbuster",
    "commercial_ad",
    "motion_2d",
    "cgi_3d",
    "anime_cel",
    "stick_whiteboard",
    "fresh_pastel",
)

TIER_COLORS: dict[str, tuple[int, int, int]] = {
    "native_cpu": (34, 139, 94),
    "asset_driven_cpu": (184, 122, 24),
    "animatic_preview": (78, 102, 168),
}

SAMPLES: dict[str, dict] = {
    "blockbuster": {
        "caption": "ACT I: NIGHT SIGNAL",
        "params": {"mode": "flat_infographic", "variant": "storyboard_animatic", "title": "SCENE 01 / 35MM", "focal_mm": 35, "camera_move": "dolly_in"},
        "frame_idx": 18,
    },
    "commercial_ad": {
        "caption": "PURE BOTANICAL SERUM",
        "params": {"mode": "ken_burns_25d", "motion": "specular_sweep"},
        "frame_idx": 16,
    },
    "motion_2d": {
        "caption": "2D KINETIC SYSTEM",
        "params": {"mode": "flat_infographic", "variant": "title_split", "title": "REELFORGE", "subtitle": "CPU MOTION GRAPHICS"},
        "frame_idx": 20,
    },
    "cgi_3d": {
        "caption": "PBR STUDIO ORBIT",
        "params": {"mode": "flat_infographic", "variant": "gauge", "title": "3D PIPELINE", "progress": 0.86},
        "frame_idx": 20,
    },
    "anime_cel": {
        "caption": "ON-TWOS CEL ACTION",
        "params": {"mode": "manga_motion", "cadence": 2, "speedlines": "radial", "speech_text": "READY!"},
        "frame_idx": 18,
    },
    "stick_whiteboard": {
        "caption": "HOW IT WORKS",
        "params": {"mode": "stick_figure", "canvas": "whiteboard_paper", "pose": "point_board", "boil_hz": 8.0},
        "frame_idx": 20,
    },
    "fresh_pastel": {
        "caption": "MORNING CALM",
        "params": {"mode": "ken_burns_25d", "motion": "push_in"},
        "frame_idx": 18,
    },
}


def _load_ui_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(find_font(), size)
    except (FileNotFoundError, OSError):
        return ImageFont.load_default(size)


def _synthetic_plate(style_id: str, width: int, height: int) -> np.ndarray | None:
    """Deterministic procedural still image for asset-driven CPU styles (no external files)."""
    if style_id == "commercial_ad":
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        bg[..., 0] = np.rint(236 - 24 * y)
        bg[..., 1] = np.rint(238 - 18 * y)
        bg[..., 2] = np.rint(242 - 14 * y)
        # Studio plinth & clean glass serum bottle
        cv2.ellipse(bg, (width // 2, int(height * 0.72)), (int(width * 0.30), int(height * 0.06)), 0, 0, 360, (190, 200, 205), -1, cv2.LINE_AA)
        bw, bh = int(width * 0.24), int(height * 0.34)
        bx0, by0 = width // 2 - bw // 2, int(height * 0.36)
        cv2.rectangle(bg, (bx0, by0), (bx0 + bw, by0 + bh), (78, 128, 112), -1)
        cv2.rectangle(bg, (bx0 + 6, by0 + 10), (bx0 + bw // 4, by0 + bh - 10), (145, 198, 180), -1)
        # Cap and label
        nw = bw // 2
        cv2.rectangle(bg, (width // 2 - nw // 2, by0 - bh // 4), (width // 2 + nw // 2, by0), (42, 48, 46), -1)
        cv2.rectangle(bg, (bx0 + 8, by0 + bh // 3), (bx0 + bw - 8, by0 + int(bh * 0.72)), (242, 245, 240), -1)
        return bg
    if style_id == "anime_cel":
        # Two-tone cel sky, crisp clouds, stylized mountain & silhouette
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        bg[..., 0] = np.rint(240 - 45 * y)  # B
        bg[..., 1] = np.rint(182 - 30 * y)  # G
        bg[..., 2] = np.rint(92 + 120 * y)  # R warm sunset horizon
        cv2.circle(bg, (int(width * 0.72), int(height * 0.28)), int(width * 0.14), (175, 235, 255), -1, cv2.LINE_AA)
        pts = np.array([[0, int(height * 0.68)], [int(width * 0.28), int(height * 0.46)], [int(width * 0.56), int(height * 0.62)],
                        [int(width * 0.82), int(height * 0.44)], [width, int(height * 0.64)], [width, height], [0, height]], np.int32)
        cv2.fillPoly(bg, [pts], (95, 58, 72))
        cv2.polylines(bg, [pts[:5]], False, (25, 20, 32), 3, cv2.LINE_AA)
        # Cel character shoulder & scarf silhouette in foreground
        cv2.circle(bg, (int(width * 0.48), int(height * 0.47)), int(width * 0.11), (42, 34, 52), -1, cv2.LINE_AA)
        scarf = np.array([[int(width * 0.36), int(height * 0.57)], [int(width * 0.62), int(height * 0.55)],
                          [int(width * 0.85), int(height * 0.63)], [int(width * 0.54), int(height * 0.66)]], np.int32)
        cv2.fillPoly(bg, [scarf], (68, 74, 224))
        cv2.polylines(bg, [scarf], True, (22, 18, 28), 3, cv2.LINE_AA)
        return bg
    if style_id == "fresh_pastel":
        y = np.linspace(0, 1, height, dtype=np.float32)[:, None]
        bg = np.zeros((height, width, 3), dtype=np.uint8)
        bg[..., 0] = np.rint(228 + 14 * y)  # soft cream/sage pastel
        bg[..., 1] = np.rint(238 + 8 * y)
        bg[..., 2] = np.rint(244 - 6 * y)
        # Soft botanical arch & sage leaves
        cv2.ellipse(bg, (width // 2, int(height * 0.54)), (int(width * 0.32), int(height * 0.26)), 0, 180, 360, (206, 224, 214), -1, cv2.LINE_AA)
        cv2.rectangle(bg, (int(width * 0.18), int(height * 0.54)), (int(width * 0.82), int(height * 0.80)), (206, 224, 214), -1)
        cv2.line(bg, (int(width * 0.48), int(height * 0.78)), (int(width * 0.52), int(height * 0.34)), (112, 146, 126), 3, cv2.LINE_AA)
        for dy, dx, ang in ((0.44, -22, -32), (0.52, 24, 28), (0.62, -20, -24)):
            cv2.ellipse(bg, (int(width * 0.50 + dx), int(height * dy)), (24, 11), ang, 0, 360, (124, 162, 138), -1, cv2.LINE_AA)
        return bg
    return None


def _render_style_tile(style_id: str, tile_w: int = 264, tile_h: int = 344) -> np.ndarray:
    render_w, render_h = 360, 480
    pack = STYLE_PACKS[style_id]
    cfg = SAMPLES[style_id]
    spec = Canvas2DSpec(**cfg["params"])
    src_img = _synthetic_plate(style_id, render_w, render_h)
    paint = painter(spec, render_w, render_h, seed=7 + CORE_STYLES.index(style_id), duration_s=2.0, src_img=src_img)
    raw = paint(cfg["frame_idx"], 24)
    look = Look(lut=pack.lut, grain=min(pack.grain, 1.0), letterbox=pack.letterbox, seed=42)
    _, frame = list(graded(look, ((0, raw) for _ in (0,)), render_w, render_h))[0]

    # Overlay a real CardLayer caption solved against the graded frame
    sa = SafeArea(top=0.08, bottom=0.05 if style_id == "stick_whiteboard" else (0.12 if pack.letterbox == "none" else 0.24), left=0.06, right=0.06)
    tl = Timeline(
        width=render_w,
        height=render_h,
        total_frames=2,
        safe_area=sa,
        cuts=(Cut(id="s", first=0, last=1, source=Path("demo.mp4")),),
    )
    card_kw: dict = {"text": cfg["caption"], "first": 0, "last": 1, "position": "bottom", "size": 0.072}
    if pack.caption_preset in ("pastel_ink", "ad_packshot"):
        card_kw |= {"color": "#2B302C", "backing": "clean_shadow" if pack.caption_preset == "pastel_ink" else "box"}
    elif pack.caption_preset in ("anime_outline", "bold_pop"):
        card_kw |= {"color": "#FFFFFF", "backing": "outline", "size": 0.10}
    else:
        card_kw |= {"color": "#F5F5F0", "backing": "edge_band", "size": 0.068}
    layer = CardLayer(Card(**card_kw), tl)
    layer.solve([frame])
    out = frame.copy()
    layer.draw(out, 0)
    return cv2.resize(out, (tile_w, tile_h), interpolation=cv2.INTER_AREA)


def render_showcase(out_path: Path) -> Path:
    tile_w, tile_h = 264, 344
    cols, rows = 4, 2
    gap, pad_x, pad_top, header_h, footer_h = 16, 22, 18, 64, 62
    canvas_w = pad_x * 2 + cols * tile_w + (cols - 1) * gap
    canvas_h = pad_top + header_h + rows * (tile_h + footer_h) + (rows - 1) * gap + pad_top

    canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 21, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_ui_font(24)
    f_sub = _load_ui_font(13)
    f_name = _load_ui_font(13)
    f_meta = _load_ui_font(10)

    draw.text((pad_x, pad_top), "ReelForge v3.1.0  |  7 Core StylePacks (Pure-CPU Deterministic Showcase)", fill=(242, 245, 248), font=f_title)
    draw.text(
        (pad_x, pad_top + 34),
        "Rendered with canvas2d + built-in LUT/letterbox + WCAG CardLayer. Badges denote honest CPU render_fidelity tier.",
        fill=(156, 168, 184),
        font=f_sub,
    )

    for idx, style_id in enumerate(CORE_STYLES):
        r, c = divmod(idx, cols)
        x = pad_x + c * (tile_w + gap)
        y = pad_top + header_h + r * (tile_h + footer_h + gap)
        tile_bgr = _render_style_tile(style_id, tile_w, tile_h)
        tile_pil = Image.fromarray(cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2RGB))

        # Card frame
        draw.rounded_rectangle((x - 1, y - 1, x + tile_w + 1, y + tile_h + footer_h), radius=10, fill=(28, 32, 40), outline=(56, 64, 78))
        canvas.paste(tile_pil, (x, y))

        pack = get_style(style_id)
        tier = pack.honesty_tier
        badge_col = TIER_COLORS.get(tier, (90, 96, 112))
        bx0, by0 = x + 8, y + 8
        tw = int(draw.textlength(tier, font=f_meta)) + 14
        draw.rounded_rectangle((bx0, by0, bx0 + tw, by0 + 20), radius=6, fill=badge_col)
        draw.text((bx0 + 7, by0 + 3), tier, fill=(255, 255, 255), font=f_meta)

        short_titles = {
            "anime_cel": "Anime Cel",
            "stick_whiteboard": "Stick Whiteboard",
            "fresh_pastel": "Fresh Pastel",
        }
        title_label = short_titles.get(pack.id, pack.title)
        draw.text((x + 10, y + tile_h + 10), f"{pack.id} · {title_label}", fill=(238, 242, 246), font=f_name)
        meta_txt = f"{pack.lut or 'no-lut'} | {pack.letterbox} | c{pack.cadence} | {pack.caption_preset}"
        draw.text((x + 10, y + tile_h + 34), meta_txt, fill=(154, 166, 182), font=f_meta)

    # 8th slot: Legend & honest tier summary card
    lx = pad_x + 3 * (tile_w + gap)
    ly = pad_top + header_h + (tile_h + footer_h + gap)
    draw.rounded_rectangle((lx - 1, ly - 1, lx + tile_w + 1, ly + tile_h + footer_h), radius=10, fill=(24, 28, 36), outline=(56, 64, 78))
    draw.text((lx + 16, ly + 22), "Honest Render Tiers", fill=(242, 245, 248), font=f_name)
    legend = [
        ("native_cpu", "Deterministic CPU output", "motion_2d, stick_whiteboard, cgi_3d*"),
        ("asset_driven_cpu", "Best with your stills/art", "commercial_ad, anime_cel, fresh_pastel"),
        ("animatic_preview", "2.39:1 storyboard on CPU", "blockbuster (upgrade via ComfyUI/Fal)"),
    ]
    cy = ly + 62
    for key, line1, line2 in legend:
        col = TIER_COLORS[key]
        draw.rounded_rectangle((lx + 16, cy, lx + 16 + int(draw.textlength(key, font=f_meta)) + 14, cy + 20), radius=6, fill=col)
        draw.text((lx + 23, cy + 3), key, fill=(255, 255, 255), font=f_meta)
        draw.text((lx + 16, cy + 26), line1, fill=(225, 232, 240), font=f_sub)
        draw.text((lx + 16, cy + 44), line2, fill=(142, 154, 170), font=f_meta)
        cy += 84
    draw.text((lx + 16, ly + tile_h - 14), "* cgi_3d uses Three.js/Blender when", fill=(142, 154, 170), font=f_meta)
    draw.text((lx + 16, ly + tile_h + 4), "installed; canvas2d fallback otherwise.", fill=(142, 154, 170), font=f_meta)
    draw.text((lx + 16, ly + tile_h + 30), "All QA gates enforced; forecasts UNVERIFIED.", fill=(180, 194, 210), font=f_meta)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    quantized = canvas.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    quantized.save(out_path, format="PNG", optimize=True)
    return out_path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render ReelForge v3.1.0 7-style CPU showcase PNG.")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/assets/styles_showcase.png")
    args = ap.parse_args(argv)
    out = render_showcase(args.out)
    size_kb = out.stat().st_size / 1024
    print(f"wrote {out} ({size_kb:.1f} KB)")
    if out.stat().st_size >= 450 * 1024:
        print(f"error: {out.name} exceeds 450 KB limit ({size_kb:.1f} KB)", file=sys.stderr)
        return 1
    from tools.privacy_scan import scan_blob

    if findings := scan_blob(out.name, out.read_bytes(), frozenset()):
        print(f"error: privacy scan flagged {findings}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
