"""Deterministic pure-CPU 2D animation and motion-graphics backend (NumPy + OpenCV + Pillow).

Every frame is a pure function of `(seed, frame_idx / fps)` with zero GPU, zero browser, and zero network calls.
Modes:
  - stick_figure: articulated 2D stick-figure kinematics, progressive whiteboard drawing, 8 Hz line boil, 3 canvases
  - manga_motion: diagonal panel wipe-in, flash-safe radial/diagonal speedlines, speech bubble, damped shake, cadence hold
  - ken_burns_25d: smooth push/pull/pan, 2.5D depth parallax, and commercial specular sheen sweep (motion_evidence="synthetic")
  - flat_infographic: crisp flat vector motion graphics (split title, radial gauge, checklist, packshot, 2.39:1 storyboard animatic)
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from reelforge.media import Encoder, luminance, probe, read_image

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .threejs_fx import HEX, rgb

CACHE_VERSION = 1

_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/msjh.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
)


def _bgr_tuple(hex_color: str) -> tuple[int, int, int]:
    r, g, b = rgb(hex_color)
    return (b, g, r)


def _rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    return rgb(hex_color)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(10, int(size))
    for path in (os.environ.get("REELFORGE_FONT"), *_FONT_CANDIDATES):
        if path and Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _ease_continuous(u: float) -> float:
    """Smooth ease-in-out with a strong non-zero slope floor (>= 0.65) so boundary frames never stall."""
    u = max(0.0, min(1.0, u))
    return 0.35 * (0.5 - 0.5 * math.cos(math.pi * u)) + 0.65 * u


def _ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def _cover_fit(img_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Center-crop and scale BGR image to exact (height, width) without distortion."""
    sh, sw = img_bgr.shape[:2]
    if sw == width and sh == height:
        return img_bgr.copy()
    scale = max(width / max(sw, 1), height / max(sh, 1))
    nw, nh = max(width, int(round(sw * scale))), max(height, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=interp)
    x0 = (nw - width) // 2
    y0 = (nh - height) // 2
    return resized[y0 : y0 + height, x0 : x0 + width].copy()


def _clamp_delta_luma(out_bgr: np.ndarray, ref_bgr: np.ndarray, max_delta: float = 0.055) -> np.ndarray:
    """Mathematically lock relative luminance shift against ref_bgr below max_delta (< 0.08 flash_gate safe)."""
    l_ref = float(luminance(ref_bgr[::4, ::4, ::-1]).mean())
    l_out = float(luminance(out_bgr[::4, ::4, ::-1]).mean())
    delta = abs(l_out - l_ref)
    if delta >= max_delta:
        blend = (max_delta * 0.85) / max(delta, 1e-6)
        return cv2.addWeighted(out_bgr, blend, ref_bgr, 1.0 - blend, 0)
    return out_bgr


def _draw_pil_texts(
    frame_bgr: np.ndarray,
    draw_fn: Callable[[ImageDraw.ImageDraw, int, int], None],
) -> np.ndarray:
    """Apply crisp Pillow typography/vector drawing onto a BGR NumPy frame."""
    h, w = frame_bgr.shape[:2]
    pil_im = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_im)
    draw_fn(draw, w, h)
    return cv2.cvtColor(np.asarray(pil_im), cv2.COLOR_RGB2BGR)


class Canvas2DSpec(Strict):
    """Declarative parameters for the pure-CPU canvas2d renderer."""

    mode: Literal["stick_figure", "manga_motion", "ken_burns_25d", "flat_infographic"] = "flat_infographic"
    # stick_figure fields
    pose: Literal["walk", "wave", "point_board", "think", "jump", "talk"] = "point_board"
    canvas: Literal["whiteboard_paper", "grid_paper", "chalkboard"] = "whiteboard_paper"
    boil_hz: float = Field(default=8.0, ge=0.0, le=24.0)
    stroke_progress: float = Field(default=1.0, ge=0.0, le=1.0)
    # manga_motion fields
    speedlines: Literal["radial", "diagonal", "none"] = "radial"
    speech_text: str = Field(default="", max_length=120)
    shake: float = Field(default=1.0, ge=0.0, le=3.0)
    cadence: Literal[1, 2, 3] = 2
    # ken_burns_25d fields
    motion: Literal["push_in", "pull_out", "pan_lr", "parallax_depth", "specular_sweep"] = "push_in"
    zoom_amount: float = Field(default=0.14, ge=0.02, le=0.40)
    # flat_infographic fields
    variant: Literal["default", "title_split", "gauge", "checklist", "packshot", "storyboard_animatic"] = "default"
    title: str = Field(default="", max_length=120)
    subtitle: str = Field(default="", max_length=160)
    items: tuple[str, ...] = ()
    price: str = Field(default="", max_length=40)
    cta: str = Field(default="", max_length=60)
    progress: float = Field(default=0.82, ge=0.0, le=1.0)
    focal_mm: int = Field(default=35, ge=12, le=200)
    camera_move: Literal["dolly_in", "pan_right", "tilt_up", "crane"] = "dolly_in"
    # shared styling
    bg: str | None = Field(default=None, pattern=HEX)
    ink: str | None = Field(default=None, pattern=HEX)
    accent: str = Field(default="#D94E41", pattern=HEX)
    speed: float = Field(default=1.0, gt=0.0, le=4.0)


def _source_image_for_job(job: JobSpec) -> np.ndarray | None:
    path: Path | None = None
    if job.frames and job.frames.start:
        path = job.frames.start
    elif job.refs:
        path = job.refs[0].path
    if path is None:
        return None
    return read_image(path)


# -------------------- Mode 1: stick_figure --------------------
def _build_stick_figure_painter(
    spec: Canvas2DSpec,
    width: int,
    height: int,
    seed: int,
    duration_s: float,
    _src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    unit = min(width, height)
    stroke_w = max(4, int(round(unit / 112)))

    # Precompute subtle static paper/chalk texture with guaranteed low variance (<= 3.5 at 180x320)
    small_h, small_w = max(64, height // 4), max(64, width // 4)
    if spec.canvas == "chalkboard":
        # Realistic dark slate #1A2421 (RGB 26,36,33 -> luma ~32.7 >= 30, well above black_frames)
        base_col = np.array(_bgr_tuple(spec.bg or "#1A2421"), dtype=np.float32)
        dust = cv2.GaussianBlur(rng.normal(2.5, 3.2, (small_h, small_w)).astype(np.float32), (0, 0), 3.0)
        dust_full = cv2.resize(dust, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
        bg_static = np.clip(base_col + dust_full, 28, 56).astype(np.uint8)
        ink_col = _bgr_tuple(spec.ink or "#F2F4EE")
        accent_col = _bgr_tuple(spec.accent if spec.accent != "#D94E41" else "#F4D35E")
        secondary_col = _bgr_tuple("#8FD3C7")
    else:
        default_bg = "#F7F6F1" if spec.canvas == "whiteboard_paper" else "#F5F8FB"
        base_col = np.array(_bgr_tuple(spec.bg or default_bg), dtype=np.float32)
        fiber = cv2.GaussianBlur(rng.normal(0.0, 1.2, (small_h, small_w)).astype(np.float32), (0, 0), 1.4)
        fiber_full = cv2.resize(fiber, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
        bg_static = np.clip(base_col + fiber_full, 232, 252).astype(np.uint8)
        ink_col = _bgr_tuple(spec.ink or "#1E242B")
        accent_col = _bgr_tuple(spec.accent)
        secondary_col = _bgr_tuple("#2A6F97")

    grid_col = _bgr_tuple("#DCE6F0")
    grid_step = max(24, int(round(unit / 15)))

    def _boil_offset(boil_idx: int, key: int, amp: float) -> tuple[float, float]:
        if spec.boil_hz <= 0.0 or amp <= 0.0:
            return (0.0, 0.0)
        s = (seed * 2654435761 + boil_idx * 40503 + key * 2246822519) & 0xFFFFFFFF
        a = ((s ^ (s >> 13)) * 1274126177) & 0xFFFFFFFF
        b = ((a ^ (a >> 16)) * 668265263) & 0xFFFFFFFF
        dx = ((a & 0xFFFF) / 32767.5 - 1.0) * amp
        dy = ((b & 0xFFFF) / 32767.5 - 1.0) * amp
        return dx, dy

    def _hand_line(img: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], color: tuple[int, int, int],
                   thickness: int, boil_idx: int, key: int, progress: float = 1.0) -> None:
        if progress <= 0.0:
            return
        segs = 6
        pts = []
        amp = max(1.0, unit * 0.0024)
        for i in range(segs + 1):
            f = (i / segs) * min(1.0, progress)
            bx, by = _boil_offset(boil_idx, key * 31 + i, amp)
            px = p0[0] + (p1[0] - p0[0]) * f + bx
            py = p0[1] + (p1[1] - p0[1]) * f + by
            pts.append([int(round(px)), int(round(py))])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)

    def _hand_bezier(img: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float],
                     color: tuple[int, int, int], thickness: int, boil_idx: int, key: int, progress: float) -> None:
        if progress <= 0.01:
            return
        steps = 24
        count = max(2, int(round(steps * min(1.0, progress))))
        amp = max(0.8, unit * 0.0022)
        pts = []
        for i in range(count + 1):
            u = (i / steps)
            if u > progress:
                u = progress
            iu = 1.0 - u
            bx, by = _boil_offset(boil_idx, key * 47 + i, amp)
            x = iu * iu * p0[0] + 2 * iu * u * p1[0] + u * u * p2[0] + bx
            y = iu * iu * p0[1] + 2 * iu * u * p1[1] + u * u * p2[1] + by
            pts.append([int(round(x)), int(round(y))])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, color, thickness, cv2.LINE_AA)

    def _hand_circle(img: np.ndarray, cx: float, cy: float, radius: float, color: tuple[int, int, int],
                     thickness: int, boil_idx: int, key: int) -> None:
        n_pts = 20
        amp = max(0.9, unit * 0.0024)
        pts = []
        for i in range(n_pts):
            ang = 2.0 * math.pi * i / n_pts
            bx, by = _boil_offset(boil_idx, key * 53 + i, amp)
            pts.append([int(round(cx + math.cos(ang) * radius + bx)), int(round(cy + math.sin(ang) * radius + by))])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], True, color, thickness, cv2.LINE_AA)

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        boil_idx = int(math.floor(t * spec.boil_hz)) if spec.boil_hz > 0 else 0
        img = bg_static.copy()

        # Subtle drifting grid for grid_paper (16 px/s)
        if spec.canvas == "grid_paper":
            ox = int(round((t * 16.0) % grid_step))
            oy = int(round((t * 8.0) % grid_step))
            for gx in range(ox, width, grid_step):
                cv2.line(img, (gx, 0), (gx, height), grid_col, 1, cv2.LINE_AA)
            for gy in range(oy, height, grid_step):
                cv2.line(img, (0, gy), (width, gy), grid_col, 1, cv2.LINE_AA)

        # Layout coordinates scaled to both vertical (9:16), square (1:1), and horizontal (16:9)
        vertical = height > width
        if vertical:
            fig_cx = width * 0.30
            fig_ground = height * 0.72
            board_x0, board_y0 = width * 0.14, height * 0.18
            board_w, board_h = width * 0.66, height * 0.28
            fig_scale = unit * 0.34
        else:
            fig_cx = width * 0.25
            fig_ground = height * 0.80
            board_x0, board_y0 = width * 0.44, height * 0.16
            board_w, board_h = width * 0.44, height * 0.52
            fig_scale = unit * 0.44

        # Progressive whiteboard drawing (box + Bezier curve + arrow + live data bars)
        draw_p = max(0.10, min(1.0, spec.stroke_progress * (0.14 + 0.86 * _ease_continuous(u))))
        bx0, by0 = board_x0, board_y0
        bx1, by1 = board_x0 + board_w, board_y0 + board_h
        # 4 sides of whiteboard diagram box drawn progressively
        p_box = min(1.0, draw_p * 2.4)
        _hand_line(img, (bx0, by0), (bx1, by0), ink_col, stroke_w, boil_idx, 101, min(1.0, p_box * 4.0))
        _hand_line(img, (bx1, by0), (bx1, by1), ink_col, stroke_w, boil_idx, 102, min(1.0, max(0.0, p_box * 4.0 - 1.0)))
        _hand_line(img, (bx1, by1), (bx0, by1), ink_col, stroke_w, boil_idx, 103, min(1.0, max(0.0, p_box * 4.0 - 2.0)))
        _hand_line(img, (bx0, by1), (bx0, by0), ink_col, stroke_w, boil_idx, 104, min(1.0, max(0.0, p_box * 4.0 - 3.0)))

        # Progressive Bezier trend arc inside whiteboard with live animated control point and sweeping pen dot
        p_curve = min(1.0, max(0.18, draw_p))
        c0 = (bx0 + board_w * 0.08, by1 - board_h * 0.20)
        c1 = (bx0 + board_w * (0.46 + 0.14 * math.cos(t * 3.8)), by1 - board_h * (0.28 + 0.24 * math.sin(t * 4.2)))
        c2 = (bx0 + board_w * 0.90, by0 + board_h * (0.22 + 0.10 * math.cos(t * 3.1)))
        _hand_bezier(img, c0, c1, c2, accent_col, stroke_w + 2, boil_idx, 110, p_curve)

        # Animated arrow tip + live sweeping highlight dot gliding continuously along the curve
        tip_u = min(p_curve, 0.15 + 0.85 * ((t * 0.65) % 1.0))
        tip = (
            (1 - tip_u) ** 2 * c0[0] + 2 * (1 - tip_u) * tip_u * c1[0] + tip_u ** 2 * c2[0],
            (1 - tip_u) ** 2 * c0[1] + 2 * (1 - tip_u) * tip_u * c1[1] + tip_u ** 2 * c2[1],
        )
        cv2.circle(img, (int(round(tip[0])), int(round(tip[1]))), max(6, stroke_w * 2), accent_col, -1, cv2.LINE_AA)
        end_pt = (
            (1 - p_curve) ** 2 * c0[0] + 2 * (1 - p_curve) * p_curve * c1[0] + p_curve ** 2 * c2[0],
            (1 - p_curve) ** 2 * c0[1] + 2 * (1 - p_curve) * p_curve * c1[1] + p_curve ** 2 * c2[1],
        )
        arr_s = max(12.0, unit * 0.032)
        _hand_line(img, end_pt, (end_pt[0] - arr_s, end_pt[1] + arr_s * 0.15), accent_col, stroke_w, boil_idx, 111)
        _hand_line(img, end_pt, (end_pt[0] - arr_s * 0.25, end_pt[1] + arr_s), accent_col, stroke_w, boil_idx, 112)

        # Secondary diagram bars animating smoothly at offset phases (never simultaneously at zero velocity)
        p_bars = min(1.0, max(0.35, draw_p))
        for k in range(4):
            bar_x = bx0 + board_w * (0.14 + k * 0.22)
            bar_base = by1 - board_h * 0.10
            bar_h = board_h * (0.28 + 0.14 * (k % 3)) * p_bars * (0.62 + 0.38 * math.sin(t * 5.2 + k * 1.65))
            _hand_line(img, (bar_x, bar_base), (bar_x, bar_base - bar_h), secondary_col, stroke_w + 4, boil_idx, 120 + k)

        # Ground baseline
        _hand_line(img, (width * 0.10, fig_ground), (width * 0.86, fig_ground), ink_col, max(2, stroke_w - 1), boil_idx, 130)

        # Articulated stick-figure kinematics (lively continuous stride/sway so every frame moves cleanly)
        phase = t * 6.4
        walk_dx = math.sin(t * 2.4) * width * 0.18 if spec.pose == "walk" else ((u - 0.5) * width * 0.14 + math.sin(t * 3.1) * width * 0.035)
        jump_dy = -abs(math.sin(t * 5.2)) * fig_scale * 0.36 if spec.pose == "jump" else -abs(math.sin(phase)) * fig_scale * 0.06
        cx = fig_cx + walk_dx
        hip_y = fig_ground - fig_scale * 0.44 + jump_dy
        shoulder_y = hip_y - fig_scale * 0.34
        head_r = fig_scale * 0.14
        head_y = shoulder_y - head_r * 1.35
        torso_lean = math.sin(t * 3.8) * fig_scale * 0.08

        hip = (cx, hip_y)
        shoulder = (cx + torso_lean, shoulder_y)
        head = (shoulder[0] + torso_lean * 0.35, head_y)

        # Legs
        if spec.pose == "walk":
            stride = math.sin(phase) * fig_scale * 0.24
            lift_l = max(0.0, math.cos(phase)) * fig_scale * 0.09
            lift_r = max(0.0, -math.cos(phase)) * fig_scale * 0.09
            l_knee = (cx - stride * 0.45, hip_y + fig_scale * 0.22 - lift_l * 0.5)
            r_knee = (cx + stride * 0.45, hip_y + fig_scale * 0.22 - lift_r * 0.5)
            l_foot = (cx - stride, fig_ground - lift_l)
            r_foot = (cx + stride, fig_ground - lift_r)
        elif spec.pose == "jump":
            spread = fig_scale * (0.14 + 0.16 * abs(math.sin(t * 5.2)))
            l_knee = (cx - spread * 0.8, hip_y + fig_scale * 0.20)
            r_knee = (cx + spread * 0.8, hip_y + fig_scale * 0.20)
            l_foot = (cx - spread * 0.6, hip_y + fig_scale * 0.40)
            r_foot = (cx + spread * 0.6, hip_y + fig_scale * 0.40)
        else:
            stride = math.sin(phase * 0.75) * fig_scale * 0.10
            l_knee = (cx - fig_scale * 0.10 + stride * 0.5, hip_y + fig_scale * 0.22)
            r_knee = (cx + fig_scale * 0.10 - stride * 0.5, hip_y + fig_scale * 0.22)
            l_foot = (cx - fig_scale * 0.12 + stride * 0.7, fig_ground)
            r_foot = (cx + fig_scale * 0.12 - stride * 0.7, fig_ground)

        # Arms per pose
        if spec.pose == "wave":
            wave_ang = -1.15 + 0.55 * math.sin(t * 8.5)
            r_elbow = (shoulder[0] + fig_scale * 0.20, shoulder[1] - fig_scale * 0.08)
            r_hand = (r_elbow[0] + math.cos(wave_ang) * fig_scale * 0.22, r_elbow[1] + math.sin(wave_ang) * fig_scale * 0.22)
            l_elbow = (shoulder[0] - fig_scale * 0.16, shoulder[1] + fig_scale * 0.12)
            l_hand = (l_elbow[0] - fig_scale * 0.06, l_elbow[1] + fig_scale * 0.14 + math.sin(t * 4.5) * fig_scale * 0.06)
        elif spec.pose == "point_board":
            aim_x = tip[0]
            aim_y = tip[1]
            dx, dy = aim_x - shoulder[0], aim_y - shoulder[1]
            dist = max(1.0, math.hypot(dx, dy))
            arm_len = fig_scale * 0.42
            r_elbow = (shoulder[0] + dx / dist * arm_len * 0.52, shoulder[1] + dy / dist * arm_len * 0.52)
            r_hand = (shoulder[0] + dx / dist * arm_len, shoulder[1] + dy / dist * arm_len)
            l_elbow = (shoulder[0] - fig_scale * 0.15, shoulder[1] + fig_scale * 0.14)
            l_hand = (l_elbow[0] + fig_scale * 0.04, l_elbow[1] + fig_scale * 0.12 + math.cos(t * 5.0) * fig_scale * 0.06)
            # Pointer stick reaching smoothly toward active board tip
            _hand_line(img, r_hand, (r_hand[0] + dx / dist * fig_scale * 0.30, r_hand[1] + dy / dist * fig_scale * 0.30),
                       accent_col, stroke_w, boil_idx, 140)
        elif spec.pose == "think":
            r_elbow = (shoulder[0] + fig_scale * 0.14, shoulder[1] + fig_scale * 0.06)
            r_hand = (head[0] + head_r * 0.5, head[1] + head_r * 0.85)
            l_elbow = (shoulder[0] - fig_scale * 0.14, shoulder[1] + fig_scale * 0.14)
            l_hand = (shoulder[0] + fig_scale * 0.02, shoulder[1] + fig_scale * 0.18)
            # Floating animated thought dots
            for k in range(3):
                r_dot = max(3.0, head_r * (0.16 + 0.09 * k))
                dx_d = head[0] + head_r * (1.3 + k * 0.85)
                dy_d = head[1] - head_r * (0.7 + k * 0.55) + math.sin(t * 4.0 + k) * 4.0
                _hand_circle(img, dx_d, dy_d, r_dot, accent_col, max(2, stroke_w - 1), boil_idx, 150 + k)
        elif spec.pose == "jump":
            up = 0.6 + 0.4 * abs(math.sin(t * 4.5))
            l_elbow = (shoulder[0] - fig_scale * 0.18, shoulder[1] - fig_scale * 0.10 * up)
            r_elbow = (shoulder[0] + fig_scale * 0.18, shoulder[1] - fig_scale * 0.10 * up)
            l_hand = (l_elbow[0] - fig_scale * 0.10, l_elbow[1] - fig_scale * 0.18 * up)
            r_hand = (r_elbow[0] + fig_scale * 0.10, r_elbow[1] - fig_scale * 0.18 * up)
        elif spec.pose == "talk":
            g1 = math.sin(t * 6.5) * fig_scale * 0.10
            g2 = math.cos(t * 5.2) * fig_scale * 0.10
            l_elbow = (shoulder[0] - fig_scale * 0.16, shoulder[1] + fig_scale * 0.10)
            r_elbow = (shoulder[0] + fig_scale * 0.16, shoulder[1] + fig_scale * 0.10)
            l_hand = (l_elbow[0] - fig_scale * 0.08, l_elbow[1] - fig_scale * 0.05 + g1)
            r_hand = (r_elbow[0] + fig_scale * 0.12, r_elbow[1] - fig_scale * 0.08 + g2)
            # Sound wave arcs beside mouth
            for k in range(2):
                rad = head_r * (0.45 + 0.35 * k) * (0.85 + 0.25 * math.sin(t * 8.0 - k))
                cv2.ellipse(img, (int(head[0] + head_r * 1.1), int(head[1] + head_r * 0.2)),
                            (int(rad), int(rad)), 0, -40, 40, accent_col, max(2, stroke_w - 1), cv2.LINE_AA)
        else:  # walk
            arm_sw = math.sin(phase) * fig_scale * 0.20
            l_elbow = (shoulder[0] + arm_sw * 0.55, shoulder[1] + fig_scale * 0.16)
            r_elbow = (shoulder[0] - arm_sw * 0.55, shoulder[1] + fig_scale * 0.16)
            l_hand = (shoulder[0] + arm_sw, shoulder[1] + fig_scale * 0.30)
            r_hand = (shoulder[0] - arm_sw, shoulder[1] + fig_scale * 0.30)

        # Draw articulated stick figure
        _hand_circle(img, head[0], head[1], head_r, ink_col, stroke_w, boil_idx, 200)
        # Expressive eyes
        eye_r = max(2, int(round(head_r * 0.11)))
        cv2.circle(img, (int(round(head[0] - head_r * 0.28)), int(round(head[1] - head_r * 0.10))), eye_r, ink_col, -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(head[0] + head_r * 0.32)), int(round(head[1] - head_r * 0.10))), eye_r, ink_col, -1, cv2.LINE_AA)
        if spec.pose == "talk":
            mouth_h = max(2, int(round(head_r * (0.10 + 0.16 * abs(math.sin(t * 9.0))))))
            cv2.ellipse(img, (int(round(head[0] + head_r * 0.06)), int(round(head[1] + head_r * 0.35))),
                        (max(3, int(round(head_r * 0.22))), mouth_h), 0, 0, 360, accent_col, max(2, stroke_w - 1), cv2.LINE_AA)
        _hand_line(img, shoulder, hip, ink_col, stroke_w, boil_idx, 201)
        _hand_line(img, hip, l_knee, ink_col, stroke_w, boil_idx, 202)
        _hand_line(img, l_knee, l_foot, ink_col, stroke_w, boil_idx, 203)
        _hand_line(img, hip, r_knee, ink_col, stroke_w, boil_idx, 204)
        _hand_line(img, r_knee, r_foot, ink_col, stroke_w, boil_idx, 205)
        _hand_line(img, shoulder, l_elbow, ink_col, stroke_w, boil_idx, 206)
        _hand_line(img, l_elbow, l_hand, ink_col, stroke_w, boil_idx, 207)
        _hand_line(img, shoulder, r_elbow, ink_col, stroke_w, boil_idx, 208)
        _hand_line(img, r_elbow, r_hand, ink_col, stroke_w, boil_idx, 209)

        # Animated lower callout arrow + continuous sliding marker dot (never stalls on last frame)
        arrow_y = fig_ground + (height - fig_ground) * 0.28
        arrow_x0 = width * 0.14
        arrow_x1 = width * (0.24 + 0.58 * draw_p)
        _hand_line(img, (arrow_x0, arrow_y), (arrow_x1, arrow_y), secondary_col, stroke_w + 1, boil_idx, 220)
        _hand_line(img, (arrow_x1, arrow_y), (arrow_x1 - unit * 0.030, arrow_y - unit * 0.022), secondary_col, stroke_w + 1, boil_idx, 221)
        _hand_line(img, (arrow_x1, arrow_y), (arrow_x1 - unit * 0.030, arrow_y + unit * 0.022), secondary_col, stroke_w + 1, boil_idx, 222)
        slider_x = int(round(arrow_x0 + (width * 0.68) * ((t * 0.55) % 1.0)))
        cv2.circle(img, (slider_x, int(round(arrow_y))), max(6, stroke_w * 2), accent_col, -1, cv2.LINE_AA)

        if spec.title:
            txt_rgb = _rgb_tuple(spec.ink or ("#F2F4EE" if spec.canvas == "chalkboard" else "#1E242B"))
            font = _load_font(int(unit * 0.045))

            def _draw_title(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
                d.text((int(bx0 + board_w * 0.06), int(by0 + board_h * 0.08)), spec.title, fill=txt_rgb, font=font)

            img = _draw_pil_texts(img, _draw_title)
        return img

    return paint


# -------------------- Mode 2: manga_motion --------------------
def _build_manga_motion_painter(
    spec: Canvas2DSpec,
    width: int,
    height: int,
    seed: int,
    duration_s: float,
    src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    unit = min(width, height)
    bg_col = _bgr_tuple(spec.bg or "#F5F1E6")
    ink_col = _bgr_tuple(spec.ink or "#171A21")
    accent_col = _bgr_tuple(spec.accent)

    # Prepare base plate (either provided start/ref image or procedural multi-panel manga storyboard)
    overscan = 1.12
    ow, oh = int(round(width * overscan)), int(round(height * overscan))
    if src_img is not None:
        plate = _cover_fit(src_img, ow, oh)
    else:
        plate = np.full((oh, ow, 3), bg_col, dtype=np.uint8)
        # Subtle screentone gradient dots
        yy, xx = np.mgrid[0:oh, 0:ow]
        dot_step = max(8, unit // 54)
        dots = ((xx % dot_step) < (dot_step // 3)) & ((yy % dot_step) < (dot_step // 3))
        grad = (yy / max(oh, 1)).astype(np.float32)
        tone_mask = dots & (grad > 0.25)
        plate[tone_mask] = np.clip(plate[tone_mask].astype(np.int16) - 24, 0, 255).astype(np.uint8)
        # Bold manga panels (upper sky panel + slanted hero panel + bottom action strip)
        pad = max(14, int(unit * 0.05))
        bw = max(4, unit // 140)
        p1 = np.array([[pad, pad], [ow - pad, pad], [ow - pad, int(oh * 0.36)], [pad, int(oh * 0.42)]], dtype=np.int32)
        p2 = np.array([[pad, int(oh * 0.45)], [ow - pad, int(oh * 0.39)], [ow - pad, int(oh * 0.78)], [pad, int(oh * 0.82)]], dtype=np.int32)
        cv2.fillPoly(plate, [p1], _bgr_tuple("#DCE8F2"))
        cv2.fillPoly(plate, [p2], _bgr_tuple("#EDE4D3"))
        # Stylized cel sun & mountain/city silhouette inside hero panel
        cx_s, cy_s = int(ow * 0.56), int(oh * 0.56)
        cv2.circle(plate, (cx_s, cy_s), int(unit * 0.16), accent_col, -1, cv2.LINE_AA)
        sil = np.array([
            [pad + bw, int(oh * 0.80)],
            [int(ow * 0.26), int(oh * 0.58)],
            [int(ow * 0.44), int(oh * 0.67)],
            [int(ow * 0.66), int(oh * 0.50)],
            [ow - pad - bw, int(oh * 0.72)],
            [ow - pad - bw, int(oh * 0.78)],
        ], dtype=np.int32)
        cv2.fillPoly(plate, [sil], _bgr_tuple("#2C3444"))
        cv2.polylines(plate, [p1, p2], True, ink_col, bw, cv2.LINE_AA)

    # Pre-sample deterministic speedline angles/offsets
    n_lines = 44
    line_angles = np.linspace(0.0, 2.0 * math.pi, n_lines, endpoint=False) + rng.uniform(-0.04, 0.04, n_lines)
    line_inner = rng.uniform(0.32, 0.48, n_lines)
    line_thick = rng.integers(1, max(2, unit // 220 + 1), n_lines)
    matte_col = _bgr_tuple("#2A303C")  # slate matte for diagonal wipe-in (never black)

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        # Cadence step-hold: frame_idx quantized to cadence steps (e.g., on-twos k=2)
        step_idx = (frame_idx // spec.cadence) * spec.cadence
        t = (step_idx / max(1, fps)) * spec.speed
        u = min(1.0, (step_idx / max(1, fps)) / max(duration_s, 1e-3))

        # Damped camera shake + smooth continuous drift/push so held steps advance clearly
        damp = math.exp(-3.0 * t) * spec.shake
        sx = damp * width * 0.018 * math.sin(24.0 * t + 0.4) + (u - 0.5) * width * 0.035
        sy = damp * height * 0.015 * math.cos(29.0 * t + 1.1) + math.sin(t * 2.1) * height * 0.008
        zoom = 1.02 + 0.06 * _ease_continuous(u)

        mat = np.float32([
            [zoom, 0.0, (width - ow * zoom) * 0.5 + sx],
            [0.0, zoom, (height - oh * zoom) * 0.5 + sy],
        ])
        base = cv2.warpAffine(plate, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = base.copy()

        # Radial or diagonal speedlines with hard-clamped luminance delta (< 0.08 flash_gate safe)
        if spec.speedlines != "none":
            overlay = out.copy()
            cx, cy = width * 0.5, height * 0.48
            max_r = math.hypot(width, height) * 0.65
            if spec.speedlines == "radial":
                rot = t * 0.85
                for ang, ri, th in zip(line_angles, line_inner, line_thick):
                    a = float(ang) + rot
                    r0 = max_r * (float(ri) + 0.04 * math.sin(t * 7.0 + ang * 3.0))
                    p0 = (int(round(cx + math.cos(a) * r0)), int(round(cy + math.sin(a) * r0)))
                    p1 = (int(round(cx + math.cos(a) * max_r)), int(round(cy + math.sin(a) * max_r)))
                    cv2.line(overlay, p0, p1, ink_col, int(th), cv2.LINE_AA)
            else:
                diag_shift = (t * unit * 0.55) % (unit * 0.25)
                for k in range(-6, 18):
                    y0 = int(round(k * unit * 0.11 + diag_shift))
                    p0 = (-20, y0)
                    p1 = (width + 20, y0 - int(width * 0.35))
                    cv2.line(overlay, p0, p1, ink_col, max(1, unit // 360), cv2.LINE_AA)
            out = cv2.addWeighted(overlay, 0.24, out, 0.76, 0)
            out = _clamp_delta_luma(out, base, max_delta=0.05)

        # Diagonal panel wipe-in over the opening 0.35s
        wipe_u = _ease_out_cubic(min(1.0, (step_idx / max(1, fps)) / max(0.25, min(0.45, duration_s * 0.35))))
        if wipe_u < 0.995:
            diag_max = width + height
            thresh = wipe_u * diag_max
            yy, xx = np.mgrid[0:height, 0:width]
            mask = (xx + (height - yy)) <= thresh
            wiped = np.full_like(out, matte_col)
            wiped[mask] = out[mask]
            # Crisp diagonal border stroke
            border = np.abs((xx + (height - yy)) - thresh) <= max(3, unit // 180)
            wiped[border] = accent_col
            out = _clamp_delta_luma(wiped, out, max_delta=0.065) if step_idx > 0 else wiped

        # Comic speech bubble overlay
        bubble_text = spec.speech_text or spec.title or "ACTION!"
        bx = int(width * 0.64)
        by = int(height * 0.21 + math.sin(t * 3.0) * unit * 0.008)
        rx = int(width * 0.26)
        ry = int(unit * 0.085)
        bw = max(3, unit // 180)
        tail = np.array([
            [bx - int(rx * 0.35), by + int(ry * 0.72)],
            [bx - int(rx * 0.68), by + int(ry * 1.45)],
            [bx - int(rx * 0.05), by + int(ry * 0.88)],
        ], dtype=np.int32)
        cv2.fillPoly(out, [tail], (250, 250, 250))
        cv2.polylines(out, [tail], True, ink_col, bw, cv2.LINE_AA)
        cv2.ellipse(out, (bx, by), (rx, ry), 0, 0, 360, (252, 252, 252), -1, cv2.LINE_AA)
        cv2.ellipse(out, (bx, by), (rx, ry), 0, 0, 360, ink_col, bw, cv2.LINE_AA)

        font = _load_font(int(unit * 0.040))
        ink_rgb = _rgb_tuple(spec.ink or "#171A21")

        def _draw_bubble(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
            bbox = d.textbbox((0, 0), bubble_text, font=font)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            d.text((bx - tw // 2, by - th // 2 - bbox[1] // 2), bubble_text, fill=ink_rgb, font=font)

        out = _draw_pil_texts(out, _draw_bubble)
        return _clamp_delta_luma(out, base, max_delta=0.07)

    return paint


# -------------------- Mode 3: ken_burns_25d --------------------
def _build_ken_burns_painter(
    spec: Canvas2DSpec,
    width: int,
    height: int,
    seed: int,
    duration_s: float,
    src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    unit = min(width, height)
    max_scale = 1.0 + spec.zoom_amount
    ow, oh = int(round(width * (max_scale + 0.08))), int(round(height * (max_scale + 0.08)))

    if src_img is not None:
        bg_layer = _cover_fit(src_img, ow, oh)
        # Soft atmospheric blur for parallax background separation
        bg_soft = cv2.GaussianBlur(bg_layer, (0, 0), max(3.0, unit * 0.012))
        fg_layer = bg_layer
        # Elliptical soft center mask for 2.5D foreground parallax
        yy, xx = np.mgrid[0:oh, 0:ow].astype(np.float32)
        dist = ((xx - ow * 0.5) / (ow * 0.34)) ** 2 + ((yy - oh * 0.5) / (oh * 0.36)) ** 2
        fg_alpha = np.clip(1.0 - (dist - 0.55) / 0.65, 0.0, 1.0)[..., None].astype(np.float32)
    else:
        # Clean studio gradient + textured architectural ribs + botanical silhouette backdrop
        top_bgr = np.array(_bgr_tuple(spec.bg or "#E8F0EC"), dtype=np.float32)
        bot_bgr = np.clip(top_bgr * 0.78, 24, 245)
        accent_bgr = _bgr_tuple(spec.accent if spec.accent != "#D94E41" else "#2F6F5E")
        ramp = np.linspace(0.0, 1.0, oh, dtype=np.float32)[:, None, None]
        bg_layer = np.clip(top_bgr * (1.0 - ramp) + bot_bgr * ramp, 0, 255).astype(np.uint8)
        bg_layer = np.broadcast_to(bg_layer, (oh, ow, 3)).copy()
        # Crisp architectural fluted light/shadow ribs so smooth camera pan/zoom produces real visible texture motion
        yy_b, xx_b = np.mgrid[0:oh, 0:ow].astype(np.float32)
        flutes = 14.0 * np.sin(xx_b / max(10.0, unit * 0.045) * math.pi) + 10.0 * np.sin((xx_b * 0.6 + yy_b * 0.8) / max(18.0, unit * 0.09))
        bg_layer = np.clip(bg_layer.astype(np.float32) + flutes[..., None], 16, 248).astype(np.uint8)
        # Soft sunlit window circles in studio backdrop
        sun = np.zeros((oh, ow, 3), dtype=np.float32)
        cv2.circle(sun, (int(ow * 0.64), int(oh * 0.26)), int(unit * 0.34), (32.0, 38.0, 42.0), -1, cv2.LINE_AA)
        cv2.circle(sun, (int(ow * 0.28), int(oh * 0.44)), int(unit * 0.20), (20.0, 26.0, 28.0), -1, cv2.LINE_AA)
        sun = cv2.GaussianBlur(sun, (0, 0), max(10.0, unit * 0.04))
        bg_layer = np.clip(bg_layer.astype(np.float32) + sun, 0, 255).astype(np.uint8)
        # Studio plinth & layered botanical leaves for midground / foreground
        fg_layer = bg_layer.copy()
        plinth_y = int(oh * 0.72)
        cv2.rectangle(fg_layer, (0, plinth_y), (ow, oh), tuple(int(c * 0.86) for c in top_bgr), -1)
        for rx in range(0, ow, max(24, unit // 14)):
            cv2.line(fg_layer, (rx, plinth_y), (rx - int(unit * 0.14), oh), tuple(int(c * 0.76) for c in top_bgr), 2, cv2.LINE_AA)
        cv2.line(fg_layer, (0, plinth_y), (ow, plinth_y), tuple(int(c * 0.68) for c in top_bgr), 3, cv2.LINE_AA)
        # Botanical stems + layered foliage across upper/mid frame
        for stem_frac, top_frac in ((0.30, 0.26), (0.50, 0.22), (0.72, 0.30)):
            sx_p = int(ow * stem_frac)
            cv2.line(fg_layer, (sx_p, int(oh * 0.76)), (sx_p, int(oh * top_frac)), accent_bgr, max(4, unit // 125), cv2.LINE_AA)
            for side, ly, ang in ((-1, 0.62, -32), (1, 0.54, 34), (-1, 0.45, -28), (1, 0.37, 26)):
                if ly > top_frac:
                    lx = sx_p + side * int(unit * 0.085)
                    cv2.ellipse(fg_layer, (lx, int(oh * ly)), (int(unit * 0.105), int(unit * 0.042)), ang, 0, 360, accent_bgr, -1, cv2.LINE_AA)
        # Centered studio product silhouette with crisp geometric trim
        pw, ph = int(unit * 0.28), int(unit * 0.34)
        px0, py0 = int(ow * 0.50 - pw * 0.5), int(oh * 0.72 - ph)
        cv2.rectangle(fg_layer, (px0, py0), (px0 + pw, py0 + ph), _bgr_tuple("#FBFBF8"), -1)
        cv2.rectangle(fg_layer, (px0 + pw // 6, py0 + ph // 4), (px0 + 5 * pw // 6, py0 + ph // 2), accent_bgr, -1)
        cv2.rectangle(fg_layer, (px0, py0), (px0 + pw, py0 + ph), accent_bgr, max(3, unit // 170), cv2.LINE_AA)
        bg_soft = cv2.GaussianBlur(bg_layer, (0, 0), max(4.0, unit * 0.012))
        # Foreground mask covers botanical & plinth region
        fg_mask = np.zeros((oh, ow), dtype=np.float32)
        cv2.ellipse(fg_mask, (ow // 2, int(oh * 0.54)), (int(ow * 0.34), int(oh * 0.34)), 0, 0, 360, 1.0, -1)
        fg_alpha = cv2.GaussianBlur(fg_mask, (0, 0), max(8.0, unit * 0.03))[..., None]

    # Soft drifting foreground bokeh / studio light motes for continuous depth cues
    motes_x = rng.uniform(0.05, 0.95, 28)
    motes_y = rng.uniform(0.05, 0.95, 28)
    motes_r = rng.uniform(4.0, 11.0, 28)
    motes_v = rng.uniform(0.6, 1.5, 28)

    def _sample(layer: np.ndarray, scale: float, pan_x: float, pan_y: float) -> np.ndarray:
        mat = np.float32([
            [scale, 0.0, (width - layer.shape[1] * scale) * 0.5 + pan_x],
            [0.0, scale, (height - layer.shape[0] * scale) * 0.5 + pan_y],
        ])
        return cv2.warpAffine(layer, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    yy_f, xx_f = np.mgrid[0:height, 0:width].astype(np.float32)
    diag_coord = (xx_f / max(width, 1)) * 0.85 + (yy_f / max(height, 1)) * 0.52  # ~32 degree diagonal sheen axis

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        e = _ease_continuous(u)
        base_fit = width / max(ow, 1)
        eff_zoom = max(spec.zoom_amount, 0.22)
        drift_x = (e - 0.5) * width * 0.16
        drift_y = -(e - 0.5) * height * 0.06

        if spec.motion == "push_in":
            sc = base_fit * (1.0 + eff_zoom * e)
            out = _sample(fg_layer, sc, drift_x, drift_y)
        elif spec.motion == "pull_out":
            sc = base_fit * (1.0 + eff_zoom * (1.0 - e))
            out = _sample(fg_layer, sc, -drift_x, -drift_y)
        elif spec.motion == "pan_lr":
            sc = base_fit * (1.0 + eff_zoom)
            span = max(width * 0.14, (ow * sc - width) * 0.46)
            out = _sample(fg_layer, sc, span * (1.0 - 2.0 * e), drift_y * 0.5)
        elif spec.motion == "parallax_depth":
            bg_sc = base_fit * (1.0 + eff_zoom * 0.55 * e)
            fg_sc = base_fit * (1.0 + eff_zoom * 1.25 * e)
            pan_bg = (e - 0.5) * width * 0.08
            pan_fg = -(e - 0.5) * width * 0.14
            b_img = _sample(bg_soft, bg_sc, pan_bg, 0.0).astype(np.float32)
            f_img = _sample(fg_layer, fg_sc, pan_fg, -(e - 0.5) * height * 0.05).astype(np.float32)
            a_img = _sample(fg_alpha, fg_sc, pan_fg, -(e - 0.5) * height * 0.05)
            if a_img.ndim == 2:
                a_img = a_img[..., None]
            out = np.clip(b_img * (1.0 - a_img) + f_img * a_img, 0, 255).astype(np.uint8)
        else:  # specular_sweep
            sc = base_fit * (1.0 + eff_zoom * 0.70 * e)
            base = _sample(fg_layer, sc, drift_x * 0.85, drift_y * 0.5)
            # Soft drop shadow vignette along bottom/edges for commercial studio feel
            sh_y = np.clip((yy_f / max(height, 1) - 0.72) / 0.28, 0.0, 1.0)[..., None]
            shaded = base.astype(np.float32) * (1.0 - 0.14 * sh_y)
            # Silky diagonal specular highlight sweep (continuous modulo sweep + bounded luma delta < 0.06)
            sweep_pos = -0.25 + 1.95 * ((t * 0.55) % 1.0)
            band = np.exp(-((diag_coord - sweep_pos) / 0.14) ** 2)[..., None]
            sheen = shaded + band * 52.0
            out = _clamp_delta_luma(np.clip(sheen, 0, 255).astype(np.uint8), base, max_delta=0.055)

        # Gentle drifting atmospheric bokeh motes across all 2.5D modes
        for mx, my, mr, mv in zip(motes_x, motes_y, motes_r, motes_v):
            px = int(((mx + t * 0.09 * mv) % 1.0) * width)
            py = int(((my - t * 0.06 * mv) % 1.0) * height)
            rad = max(2, int(mr * unit / 640))
            cv2.circle(out, (px, py), rad, (240, 245, 248), -1, cv2.LINE_AA)
        return out

    return paint


# -------------------- Mode 4: flat_infographic --------------------
def _build_flat_infographic_painter(
    spec: Canvas2DSpec,
    width: int,
    height: int,
    seed: int,
    duration_s: float,
    _src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    unit = min(width, height)
    bg_hex = spec.bg or ("#18202C" if spec.variant == "storyboard_animatic" else "#141B2D")
    ink_hex = spec.ink or "#F8FAFC"
    acc_hex = spec.accent if spec.accent != "#D94E41" else ("#38BDF8" if spec.variant != "storyboard_animatic" else "#F59E0B")
    bg_bgr = _bgr_tuple(bg_hex)
    ink_bgr = _bgr_tuple(ink_hex)
    acc_bgr = _bgr_tuple(acc_hex)
    sec_bgr = _bgr_tuple("#22C55E" if spec.variant != "storyboard_animatic" else "#94A3B8")
    card_bgr = tuple(min(255, c + 18) for c in bg_bgr)
    ink_rgb = _rgb_tuple(ink_hex)
    acc_rgb = _rgb_tuple(acc_hex)

    title_txt = spec.title or ("STORYBOARD ANIMATIC" if spec.variant == "storyboard_animatic" else "KEY INSIGHT")
    sub_txt = spec.subtitle or ("35mm Anamorphic Frame Guide" if spec.variant == "storyboard_animatic" else "Deterministic CPU Motion")
    items = spec.items or ("01  Define core message", "02  Animate clean geometry", "03  Verify technical gates")
    price_txt = spec.price or "$29"
    cta_txt = spec.cta or "EXPLORE NOW"

    # Precompute small coordinate grids for smooth kinetic motion-graphics backdrop
    bg_h, bg_w = max(64, height // 4), max(64, width // 4)
    yy_s, xx_s = np.mgrid[0:bg_h, 0:bg_w].astype(np.float32)
    ux_s, uy_s = xx_s / max(bg_w, 1), yy_s / max(bg_h, 1)
    bg_vec = np.array(bg_bgr, dtype=np.float32)
    acc_vec = np.array(acc_bgr, dtype=np.float32)

    def _kinetic_bg(t: float, *, strength: float = 0.24) -> np.ndarray:
        """Continuous sweeping diagonal wave + subtle geometric parallax bands (always moving, never flickering)."""
        w1 = 0.5 + 0.5 * np.sin((ux_s * 5.2 + uy_s * 3.4 - t * 3.2) * math.pi)
        w2 = 0.5 + 0.5 * np.cos((ux_s * 3.6 - uy_s * 4.8 + t * 2.5) * math.pi)
        mix = (strength * (0.55 * w1 + 0.45 * w2))[..., None]
        small = np.clip(bg_vec * (1.0 - mix) + acc_vec * mix, 22, 245).astype(np.uint8)
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        e = _ease_continuous(u)
        img = _kinetic_bg(t, strength=0.26)

        if spec.variant == "storyboard_animatic":
            # Honest offline 2.39:1 cinema viewfinder preview with dynamic scrolling perspective environment
            active_h = min(height, max(16, int(round(width / 2.39))))
            y0 = (height - active_h) // 2
            y1 = y0 + active_h
            # Matte slate outside active frame; rich moving volumetric atmosphere inside 2.39:1 active window
            img[:y0] = bg_bgr
            img[y1:] = bg_bgr
            vp_x = width * (0.5 + (0.18 * math.sin(t * 1.9) if spec.camera_move == "pan_right" else 0.08 * math.sin(t * 1.6)))
            vp_y = y0 + active_h * (0.48 + (-0.12 * (e - 0.5) if spec.camera_move in ("tilt_up", "crane") else 0.04 * math.cos(t * 1.8)))
            # Scrolling volumetric anamorphic light pillars & parallax corridor columns inside active window
            pillar_col = tuple(min(255, c + 44) for c in bg_bgr)
            for k in range(7):
                frac = ((k / 7.0) + t * 0.48) % 1.0
                px = int(width * frac)
                pw_col = max(8, int(width * (0.04 + 0.03 * math.sin(k + t * 2.0))))
                cv2.rectangle(img, (px - pw_col // 2, y0), (px + pw_col // 2, y1), pillar_col, -1)
            # Converging perspective floor grid + moving horizon crossbars
            grid_col = tuple(min(255, c + 68) for c in bg_bgr)
            cv2.line(img, (0, int(vp_y)), (width, int(vp_y)), grid_col, 2, cv2.LINE_AA)
            dolly_phase = (t * 1.35) % 1.0
            for k in range(-6, 7):
                ex = int(vp_x + k * width * 0.20 * (1.0 + 0.35 * e))
                cv2.line(img, (int(vp_x), int(vp_y)), (ex, y1), grid_col, 2, cv2.LINE_AA)
            for k in range(1, 7):
                frac = ((k / 6.0) + dolly_phase / 6.0) % 1.0
                gy = int(vp_y + (y1 - vp_y) * (frac ** 1.5))
                if y0 < gy < y1:
                    cv2.line(img, (0, gy), (width, gy), grid_col, 2, cv2.LINE_AA)

            # Subject blocking silhouette in active frame (dolly-scales & tracks smoothly)
            sub_s = 0.85 + 0.48 * e
            sb_w, sb_h = int(active_h * 0.32 * sub_s), int(active_h * 0.46 * sub_s)
            sb_x = int(width * 0.50 - sb_w * 0.5 - width * 0.12 * (e - 0.5))
            sb_y = int(vp_y - sb_h * 0.42)
            cv2.rectangle(img, (sb_x, sb_y), (sb_x + sb_w, sb_y + sb_h), tuple(min(255, c + 58) for c in bg_bgr), -1)
            cv2.rectangle(img, (sb_x, sb_y), (sb_x + sb_w, sb_y + sb_h), acc_bgr, max(3, unit // 180), cv2.LINE_AA)

            # 2.39:1 viewfinder corner L-brackets & center reticle
            pad_x, pad_y = max(16, int(width * 0.05)), max(12, int(active_h * 0.08))
            blen = max(18, int(min(width, active_h) * 0.14))
            bw = max(2, unit // 220)
            corners = [
                ((pad_x, y0 + pad_y), (1, 1)),
                ((width - pad_x, y0 + pad_y), (-1, 1)),
                ((pad_x, y1 - pad_y), (1, -1)),
                ((width - pad_x, y1 - pad_y), (-1, -1)),
            ]
            for (cx_b, cy_b), (dx, dy) in corners:
                cv2.line(img, (cx_b, cy_b), (cx_b + dx * blen, cy_b), ink_bgr, bw, cv2.LINE_AA)
                cv2.line(img, (cx_b, cy_b), (cx_b, cy_b + dy * blen), ink_bgr, bw, cv2.LINE_AA)
            ch_r = max(10, unit // 45)
            mx, my = width // 2, (y0 + y1) // 2
            cv2.line(img, (mx - ch_r, my), (mx + ch_r, my), acc_bgr, max(2, bw), cv2.LINE_AA)
            cv2.line(img, (mx, my - ch_r), (mx, my + ch_r), acc_bgr, max(2, bw), cv2.LINE_AA)

            # Animated camera pan/dolly arrow
            arr_len = int(width * (0.18 + 0.14 * ((t * 0.8) % 1.0)))
            ay = y1 - pad_y - max(14, active_h // 10)
            ax0 = width // 2 - arr_len // 2
            ax1 = width // 2 + arr_len // 2
            cv2.arrowedLine(img, (ax0, ay), (ax1, ay), acc_bgr, max(3, bw), cv2.LINE_AA, tipLength=0.22)

            # HUD tags (focal length, aspect, timecode, camera move)
            tag_font = _load_font(max(12, int(unit * 0.028)))
            sec = frame_idx / max(1, fps)
            tc = f"TC {int(sec // 60):02d}:{int(sec % 60):02d}:{frame_idx % max(1, fps):02d}"
            hud_left = f"{spec.focal_mm}mm ANAMORPHIC 2.39:1  |  {spec.camera_move.upper()}"

            def _draw_hud(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
                d.text((pad_x + 8, y0 + pad_y + 6), hud_left, fill=acc_rgb, font=tag_font)
                d.text((pad_x + 8, y1 - pad_y - int(unit * 0.042)), f"{title_txt}  ·  {tc}", fill=ink_rgb, font=tag_font)

            return _draw_pil_texts(img, _draw_hud)

        # Ambient moving geometric background rings & kinetic ticker bars (continuous t-driven velocity)
        orb_x = int(width * (0.76 + 0.12 * math.sin(t * 2.2)))
        orb_y = int(height * (0.20 + 0.08 * math.cos(t * 1.9)))
        cv2.circle(img, (orb_x, orb_y), int(unit * 0.25), card_bgr, max(4, unit // 140), cv2.LINE_AA)
        orb2_x = int(width * (0.22 + 0.10 * math.cos(t * 2.1)))
        orb2_y = int(height * (0.78 + 0.08 * math.sin(t * 2.4)))
        cv2.circle(img, (orb2_x, orb2_y), int(unit * 0.20), card_bgr, max(4, unit // 160), cv2.LINE_AA)

        # Margin safe area
        mx0, mx1 = int(width * 0.10), int(width * 0.84 if height > width else width * 0.90)
        mw = mx1 - mx0

        if spec.variant in ("default", "title_split"):
            # Split title reveal + animated accent bar + continuous glide marker
            bar_y = int(height * (0.24 if spec.variant == "default" else 0.48))
            bar_w = int(mw * _ease_continuous(u))
            cv2.rectangle(img, (mx0, bar_y), (mx0 + max(12, bar_w), bar_y + max(6, unit // 120)), acc_bgr, -1)
            dot_x = mx0 + int(mw * ((t * 0.65) % 1.0))
            cv2.circle(img, (dot_x, bar_y + max(3, unit // 240)), max(6, unit // 90), sec_bgr, -1, cv2.LINE_AA)
            f_title = _load_font(int(unit * 0.062))
            f_sub = _load_font(int(unit * 0.036))
            slide_px = int((1.0 - _ease_continuous(u)) * unit * 0.05)

            def _draw_split(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
                d.text((mx0, bar_y - int(unit * 0.085) + slide_px), title_txt, fill=ink_rgb, font=f_title)
                d.text((mx0, bar_y + int(unit * 0.025) - slide_px), sub_txt, fill=acc_rgb, font=f_sub)

            img = _draw_pil_texts(img, _draw_split)

        if spec.variant in ("default", "gauge"):
            # Animated multi-ring radial gauge + rotating orbital HUD arc + animated progress bar
            gc_x = int(width * 0.50)
            gc_y = int(height * (0.46 if spec.variant == "default" else 0.42))
            g_r = int(unit * (0.15 if spec.variant == "default" else 0.22))
            g_th = max(8, int(unit * 0.028))
            val = max(0.08, spec.progress * _ease_continuous(u))
            cv2.circle(img, (gc_x, gc_y), g_r, card_bgr, g_th, cv2.LINE_AA)
            cv2.ellipse(img, (gc_x, gc_y), (g_r, g_r), -90, 0, int(round(360 * val)), acc_bgr, g_th, cv2.LINE_AA)
            # Outer rotating orbital HUD ring (moves steadily on every frame)
            rot_deg = int(round((t * 145.0) % 360.0))
            cv2.ellipse(img, (gc_x, gc_y), (g_r + g_th + 8, g_r + g_th + 8), rot_deg, 0, 110, sec_bgr, max(4, g_th // 2), cv2.LINE_AA)
            cv2.ellipse(img, (gc_x, gc_y), (g_r + g_th + 8, g_r + g_th + 8), rot_deg + 180, 0, 95, acc_bgr, max(4, g_th // 2), cv2.LINE_AA)
            # Horizontal progress bar + live spectrum bars below for gauge variant
            pb_y = gc_y + g_r + int(unit * 0.07)
            pb_h = max(12, int(unit * 0.026))
            cv2.rectangle(img, (mx0, pb_y), (mx1, pb_y + pb_h), card_bgr, -1)
            cv2.rectangle(img, (mx0, pb_y), (mx0 + max(12, int(mw * val)), pb_y + pb_h), sec_bgr, -1)
            if spec.variant == "gauge":
                n_bars = 8
                bw_bar = max(10, mw // (n_bars * 2))
                base_by = pb_y + pb_h + int(unit * 0.16)
                for k in range(n_bars):
                    bx = mx0 + int((k + 0.5) * mw / n_bars)
                    bh = int(unit * (0.04 + 0.09 * (0.5 + 0.5 * math.sin(t * 5.8 + k * 0.85))))
                    cv2.rectangle(img, (bx - bw_bar // 2, base_by - bh), (bx + bw_bar // 2, base_by), acc_bgr if k % 2 == 0 else sec_bgr, -1)

            f_pct = _load_font(int(unit * 0.060))
            pct_str = f"{int(round(val * 100))}%"

            def _draw_pct(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
                bbox = d.textbbox((0, 0), pct_str, font=f_pct)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                d.text((gc_x - tw // 2, gc_y - th // 2 - bbox[1] // 2), pct_str, fill=ink_rgb, font=f_pct)

            img = _draw_pil_texts(img, _draw_pct)

        if spec.variant in ("default", "checklist"):
            # Progressive step checklist bullets & animated active indicator
            start_y = int(height * (0.64 if spec.variant == "default" else 0.26))
            row_h = int(unit * 0.095)
            f_item = _load_font(int(unit * 0.036))
            shown = items[:3]
            for idx in range(len(shown)):
                item_u = _ease_continuous(min(1.0, max(0.0, (u - idx * 0.10) / 0.80)))
                ry = start_y + idx * row_h
                sway_x = int(round(math.sin(t * 3.2 + idx * 1.4) * unit * 0.008))
                rx = mx0 + int((1.0 - item_u) * unit * 0.08) + sway_x
                cv2.rectangle(img, (rx, ry), (mx1, ry + int(row_h * 0.78)), card_bgr, -1)
                # Circular icon callout badge
                ic_x, ic_y = rx + int(row_h * 0.38), ry + int(row_h * 0.39)
                ic_r = max(8, int(row_h * 0.24))
                cv2.circle(img, (ic_x, ic_y), ic_r, sec_bgr if item_u > 0.45 else acc_bgr, -1, cv2.LINE_AA)
                if item_u > 0.45:
                    cv2.line(img, (ic_x - ic_r // 2, ic_y), (ic_x - ic_r // 8, ic_y + ic_r // 2), ink_bgr, max(2, unit // 260), cv2.LINE_AA)
                    cv2.line(img, (ic_x - ic_r // 8, ic_y + ic_r // 2), (ic_x + ic_r // 2, ic_y - ic_r // 3), ink_bgr, max(2, unit // 260), cv2.LINE_AA)

            def _draw_items(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
                for idx, item_txt in enumerate(shown):
                    item_u = _ease_continuous(min(1.0, max(0.0, (u - idx * 0.10) / 0.80)))
                    ry = start_y + idx * row_h
                    sway_x = int(round(math.sin(t * 3.2 + idx * 1.4) * unit * 0.008))
                    rx = mx0 + int((1.0 - item_u) * unit * 0.08) + sway_x
                    d.text((rx + int(row_h * 0.76), ry + int(row_h * 0.20)), item_txt, fill=ink_rgb, font=f_item)

            img = _draw_pil_texts(img, _draw_items)

        if spec.variant == "packshot":
            # Commercial price & CTA packshot layout
            card_y0, card_y1 = int(height * 0.20), int(height * 0.72)
            cv2.rectangle(img, (mx0, card_y0), (mx1, card_y1), card_bgr, -1)
            cv2.rectangle(img, (mx0, card_y0), (mx1, card_y1), acc_bgr, max(3, unit // 200))
            # Product plinth icon inside packshot card
            pc_x, pc_y = (mx0 + mx1) // 2, int((card_y0 + card_y1) * 0.46)
            pr = int(unit * (0.12 + 0.022 * math.sin(t * 4.0)))
            cv2.circle(img, (pc_x, pc_y), pr, acc_bgr, -1, cv2.LINE_AA)
            # Price pill & animated CTA button
            cta_y0 = int(height * 0.60)
            cta_h = int(unit * 0.09)
            pulse = int(round(math.sin(t * 5.2) * unit * 0.012))
            cv2.rectangle(img, (mx0 + int(mw * 0.12) - pulse, cta_y0), (mx1 - int(mw * 0.12) + pulse, cta_y0 + cta_h), sec_bgr, -1)
            f_title = _load_font(int(unit * 0.055))
            f_price = _load_font(int(unit * 0.070))
            f_cta = _load_font(int(unit * 0.040))

            def _draw_pack(d: ImageDraw.ImageDraw, _w: int, _h: int) -> None:
                d.text((mx0 + int(mw * 0.08), card_y0 + int(unit * 0.04)), title_txt, fill=ink_rgb, font=f_title)
                pb = d.textbbox((0, 0), price_txt, font=f_price)
                d.text((pc_x - (pb[2] - pb[0]) // 2, pc_y - (pb[3] - pb[1]) // 2), price_txt, fill=ink_rgb, font=f_price)
                cb = d.textbbox((0, 0), cta_txt, font=f_cta)
                d.text((pc_x - (cb[2] - cb[0]) // 2, cta_y0 + (cta_h - (cb[3] - cb[1])) // 2), cta_txt, fill=ink_rgb, font=f_cta)

            img = _draw_pil_texts(img, _draw_pack)

        return img

    return paint


_MODE_BUILDERS: dict[str, Callable[..., Callable[[int, int], np.ndarray]]] = {
    "stick_figure": _build_stick_figure_painter,
    "manga_motion": _build_manga_motion_painter,
    "ken_burns_25d": _build_ken_burns_painter,
    "flat_infographic": _build_flat_infographic_painter,
}


def mode_workflow_hash(mode: str) -> str:
    """Stable per-mode implementation hash so editing one mode never invalidates other modes' caches."""
    fn = _MODE_BUILDERS[mode]
    digest = hashlib.sha256(inspect.getsource(fn).encode("utf-8")).hexdigest()[:16]
    return f"canvas2d:v{CACHE_VERSION}:{mode}:{digest}"


def painter(
    spec: Canvas2DSpec,
    width: int,
    height: int,
    seed: int,
    *,
    duration_s: float = 4.0,
    src_img: np.ndarray | None = None,
) -> Callable[[int, int], np.ndarray]:
    """Return `paint(frame_idx, fps) -> BGR uint8 frame` for any Canvas2DSpec mode."""
    return _MODE_BUILDERS[spec.mode](spec, width, height, seed, duration_s, src_img)


class Canvas2DBackend(RenderBackend):
    """Deterministic pure-CPU 2D animation backend (`canvas2d`)."""

    name = "canvas2d"
    kinds = frozenset({"fx", "video"})

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            Canvas2DSpec(**job.params)
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out

    def workflow(self, job: JobSpec) -> str:
        spec = Canvas2DSpec(**job.params)
        return mode_workflow_hash(spec.mode)

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        spec = Canvas2DSpec(**job.params)
        meta: dict[str, Any] = {"spec": spec.model_dump(mode="json"), "mode": spec.mode, "workflow": self.workflow(job)}
        if spec.mode == "ken_burns_25d":
            meta["motion_evidence"] = "synthetic"
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata=meta)

    def submit(self, job: JobSpec) -> RenderResult:
        meta = self.plan(job).metadata
        spec = Canvas2DSpec(**job.params)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self.out_dir / f"{job.id}.mp4"
        src_img = _source_image_for_job(job)
        duration_s = max(job.num_frames / max(1, job.fps), 1.0 / max(1, job.fps))
        paint = painter(spec, job.width, job.height, job.seed, duration_s=duration_s, src_img=src_img)
        with Encoder(out, job.width, job.height, job.fps) as enc:
            for i in range(job.num_frames):
                enc.write(paint(i, job.fps).tobytes())
        if (got := probe(out)["frames"]) != job.num_frames:
            raise BackendError(f"{job.id}: encoded {got} frames, expected {job.num_frames}")
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata=meta)
