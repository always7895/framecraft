"""Tella-style audio-preserving screen recording composer (pure CPU, frame-by-frame streaming).

  framecraft screen INPUT.mp4 -o OUT.mp4 [--aspect 16:9|9:16] [--zoom-events events.json] [--pip cam.mp4] [--bgm bgm.wav]

Visual features (bounded O(1)-frame RAM for 3 GB environments):
  - Soft gradient or blurred background canvas, rounded screen window with natural drop shadow.
  - Smooth cursor/focus keyframe zoom (`zoom_events`: [{t_s, cx, cy, zoom, hold_s}]) with cubic ease-in-out
    and strict sub-pixel boundary clamping (zero jitter, zero out-of-bounds).
  - Optional rounded or circular webcam PiP overlay anchored inside safe zones (avoids bottom caption band).
  - Optional step text cards rendered via `CardLayer` (WCAG >= 4.5:1 guaranteed).

Mandatory audio preservation:
  - Preserves the original recording's microphone/system audio by default, normalized to -14 LUFS via FFmpeg.
  - When `--bgm` is given, automatically sidechain-ducks BGM under the original audio and masters to -14 LUFS.
  - Only when the input genuinely has 0 audio channels does the report record `audio_mode: "silent_source"`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from framecraft.backends.base import Strict
from framecraft.media import Encoder, atomic_write_json, audio_seconds, decode, is_media, probe, run, sha256_file, tool
from framecraft.post import audio_master
from framecraft.post.master_assembler import Card, CardLayer, Cut, Timeline

ASPECT_SIZES: dict[str, tuple[int, int]] = {"16:9": (1920, 1080), "9:16": (1080, 1920)}
CORNERS = ("top-right", "bottom-right", "top-left", "bottom-left")


class ZoomEvent(Strict):
    t_s: float = Field(ge=0.0)
    cx: float = Field(default=0.5, ge=0.0, le=1.0)
    cy: float = Field(default=0.5, ge=0.0, le=1.0)
    zoom: float = Field(default=1.6, ge=1.0, le=4.0)
    hold_s: float = Field(default=1.0, ge=0.0, le=60.0)
    ramp_s: float = Field(default=0.45, gt=0.0, le=5.0)


class StepCard(Strict):
    text: str = Field(min_length=1, max_length=200)
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    position: Literal["top", "center", "bottom"] = "bottom"
    backing: Literal["box", "edge_band", "clean_shadow", "outline"] = "edge_band"

    @model_validator(mode="after")
    def _span(self):
        if self.end_s <= self.start_s:
            raise ValueError("step card end_s must exceed start_s")
        return self


def _ease_in_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 4.0 * u * u * u if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0


def evaluate_zoom(t_s: float, events: list[ZoomEvent]) -> tuple[float, float, float]:
    """Compute (zoom, cx, cy) at timestamp t_s using smooth cubic ease-in-out blending."""
    if not events:
        return 1.0, 0.5, 0.5
    best_w = 0.0
    z_out, cx_out, cy_out = 1.0, 0.5, 0.5
    for ev in events:
        t0 = ev.t_s
        t1 = t0 + ev.ramp_s
        t2 = t1 + ev.hold_s
        t3 = t2 + ev.ramp_s
        if t_s < t0 or t_s > t3:
            continue
        if t_s < t1:
            w = _ease_in_out_cubic((t_s - t0) / ev.ramp_s)
        elif t_s <= t2:
            w = 1.0
        else:
            w = 1.0 - _ease_in_out_cubic((t_s - t2) / ev.ramp_s)
        if w > best_w:
            best_w = w
            z_out = 1.0 + (ev.zoom - 1.0) * w
            cx_out = 0.5 + (ev.cx - 0.5) * w
            cy_out = 0.5 + (ev.cy - 0.5) * w
    return max(1.0, z_out), max(0.0, min(1.0, cx_out)), max(0.0, min(1.0, cy_out))


def crop_zoom_frame(frame: np.ndarray, out_w: int, out_h: int, zoom: float, cx: float, cy: float) -> np.ndarray:
    """Sub-pixel smooth zoom and pan with strict boundary clamping so viewport never leaves frame bounds."""
    sh, sw = frame.shape[:2]
    z = max(1.0, float(zoom))
    # Preserve aspect of target window inside source frame via cover/fit scaling at z=1
    base_scale = min(out_w / sw, out_h / sh)
    eff_w = sw / z
    eff_h = sh / z
    x0 = max(0.0, min(sw - eff_w, cx * sw - eff_w / 2.0))
    y0 = max(0.0, min(sh - eff_h, cy * sh - eff_h / 2.0))
    sx = out_w / eff_w
    sy = out_h / eff_h
    scale = min(sx, sy) if z == 1.0 else max(sx, sy)
    if z == 1.0:
        scale = base_scale
        tx = (out_w - sw * scale) / 2.0
        ty = (out_h - sh * scale) / 2.0
    else:
        tx = -x0 * sx
        ty = -y0 * sy
        # Direct exact affine mapping from clamped [x0..x0+eff_w, y0..y0+eff_h] -> [0..out_w, 0..out_h]
        mat = np.float32([[sx, 0.0, tx], [0.0, sy, ty]])
        return cv2.warpAffine(frame, mat, (out_w, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    mat = np.float32([[scale, 0.0, tx], [0.0, scale, ty]])
    return cv2.warpAffine(frame, mat, (out_w, out_h), flags=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _rounded_mask(w: int, h: int, radius: int) -> np.ndarray:
    """Anti-aliased float32 alpha mask [0..1] for a rounded rectangle."""
    r = max(1, min(radius, w // 2, h // 2))
    # Supersample 2x for smooth anti-aliased corners
    sw, sh, sr = w * 2, h * 2, r * 2
    mask = np.zeros((sh, sw), np.uint8)
    cv2.rectangle(mask, (sr, 0), (sw - sr, sh), 255, -1)
    cv2.rectangle(mask, (0, sr), (sw, sh - sr), 255, -1)
    for cx, cy in ((sr, sr), (sw - sr, sr), (sr, sh - sr), (sw - sr, sh - sr)):
        cv2.circle(mask, (cx, cy), sr, 255, -1)
    small = cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA)
    return small.astype(np.float32) / 255.0


def _circle_mask(w: int, h: int) -> np.ndarray:
    sw, sh = w * 2, h * 2
    mask = np.zeros((sh, sw), np.uint8)
    cv2.circle(mask, (sw // 2, sh // 2), min(sw, sh) // 2 - 2, 255, -1)
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def _gradient_canvas(w: int, h: int) -> np.ndarray:
    """Soft studio gradient background (BGR uint8)."""
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    mix = 0.55 * y + 0.45 * x
    # Subtle slate-indigo to warm charcoal palette (BGR)
    c0 = np.array([58.0, 34.0, 26.0], dtype=np.float32)
    c1 = np.array([34.0, 22.0, 42.0], dtype=np.float32)
    glow = np.exp(-((x - 0.28) ** 2 + (y - 0.22) ** 2) / 0.28) * 28.0
    bg = c0 * (1.0 - mix[..., None]) + c1 * mix[..., None] + glow[..., None] * np.array([1.1, 0.7, 0.5], dtype=np.float32)
    return np.clip(np.rint(bg), 0, 255).astype(np.uint8)


def _apply_drop_shadow(canvas: np.ndarray, wx: int, wy: int, mask: np.ndarray) -> np.ndarray:
    """Bake a soft drop shadow for the rounded screen window directly onto the static background canvas."""
    h, w = canvas.shape[:2]
    mh, mw = mask.shape
    sh_map = np.zeros((h, w), np.float32)
    off_y = max(4, round(min(w, h) * 0.015))
    y0, y1 = max(0, wy + off_y), min(h, wy + off_y + mh)
    x0, x1 = max(0, wx), min(w, wx + mw)
    if y1 > y0 and x1 > x0:
        sh_map[y0:y1, x0:x1] = mask[y0 - (wy + off_y):y1 - (wy + off_y), x0 - wx:x1 - wx]
    sigma = max(8.0, min(w, h) * 0.025)
    shadow = cv2.GaussianBlur(sh_map, (0, 0), sigma) * 0.58
    out = canvas.astype(np.float32) * (1.0 - shadow[..., None])
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _prepare_audio(
    input_path: Path,
    channels: int,
    duration_s: float,
    bgm_path: Path | None,
    tmp_dir: Path,
    *,
    target_lufs: float = -14.0,
) -> tuple[Path | None, dict[str, Any]]:
    """Preserve original recording audio (default) with -14 LUFS normalization and optional BGM ducking."""
    if channels <= 0:
        if bgm_path is None:
            return None, {"audio_mode": "silent_source", "source_channels": 0, "lufs": None, "true_peak": None}
        bgm_trim = tmp_dir / "bgm_trim.wav"
        bgm_master = tmp_dir / "bgm_master.wav"
        run([
            tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
            "-stream_loop", "-1", "-i", str(bgm_path),
            "-t", f"{duration_s:.6f}", "-ac", "2", "-ar", "48000", "-c:a", "pcm_f32le", str(bgm_trim),
        ], out=bgm_trim)
        try:
            stats = audio_master.master(bgm_trim, bgm_master, lufs=target_lufs, max_peak=-1.5)
            return bgm_master, {"audio_mode": "bgm_only", "source_channels": 0, **stats}
        except ValueError:
            return bgm_trim, {"audio_mode": "bgm_only_silent", "source_channels": 0, "lufs": None, "true_peak": None}

    # Source HAS audio: extract intact (never drop!)
    src_wav = tmp_dir / "src_audio.wav"
    run([
        tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
        "-i", str(input_path), "-map", "0:a:0",
        "-af", f"aresample=48000,apad,atrim=end={duration_s:.6f}",
        "-ac", "2", "-c:a", "pcm_f32le", str(src_wav),
    ], out=src_wav)
    # Check RMS energy to see if the track is silent vs voiced
    raw_16k = run([
        tool("ffmpeg"), "-v", "error", "-nostdin",
        "-i", str(src_wav), "-ac", "1", "-ar", "16000", "-f", "f32le", "-",
    ]).stdout
    samples = np.frombuffer(raw_16k, "<f4").astype(np.float64)
    rms = float(np.sqrt(np.mean(samples ** 2))) if samples.size else 0.0
    is_silent_track = rms < 1e-4  # below -80 dBFS

    final_wav = tmp_dir / "master.wav"
    if bgm_path is not None:
        mix_wav = tmp_dir / "ducked.wav"
        duck_stats = audio_master.duck(bgm_path, src_wav, mix_wav, duration_s, loop=True)
        try:
            m_stats = audio_master.master(mix_wav, final_wav, lufs=target_lufs, max_peak=-2.0)
            return final_wav, {
                "audio_mode": "preserved_with_bgm_ducking",
                "source_channels": channels,
                **duck_stats,
                **m_stats,
            }
        except ValueError:
            return mix_wav, {
                "audio_mode": "preserved_with_bgm_ducking",
                "source_channels": channels,
                **duck_stats,
            }

    if is_silent_track:
        return src_wav, {"audio_mode": "preserved_silent_track", "source_channels": channels, "lufs": None, "true_peak": None}

    m_stats = audio_master.master(src_wav, final_wav, lufs=target_lufs, max_peak=-1.0)
    return final_wav, {"audio_mode": "preserved_normalized", "source_channels": channels, **m_stats}


def _pip_rect(out_w: int, out_h: int, corner: str, scale: float, has_bottom_cards: bool) -> tuple[int, int, int, int]:
    """Compute safe PiP rectangle (x, y, pw, ph) avoiding bottom subtitle/card safe zone."""
    short = min(out_w, out_h)
    pw = max(32, round(short * scale / 2) * 2)
    ph = pw
    margin_x = max(16, round(out_w * 0.04))
    margin_top = max(16, round(out_h * 0.04))
    # Reserve bottom 22% when cards may sit at bottom (or 9:16 social UI zone)
    margin_bottom = max(16, round(out_h * (0.24 if (has_bottom_cards or out_h > out_w) else 0.08)))
    x = margin_x if corner.endswith("left") else out_w - margin_x - pw
    y = margin_top if corner.startswith("top") else out_h - margin_bottom - ph
    y = max(margin_top, min(out_h - ph - margin_top, y))
    return x, y, pw, ph


def compose_screen(
    input_path: Path | str,
    out_path: Path | str,
    *,
    aspect: Literal["16:9", "9:16"] = "16:9",
    size: tuple[int, int] | None = None,
    bg_style: Literal["gradient", "blur"] = "gradient",
    zoom_events: list[dict[str, Any] | ZoomEvent] | None = None,
    pip_video: Path | str | None = None,
    pip_shape: Literal["circle", "rounded"] = "circle",
    pip_corner: str = "bottom-right",
    pip_scale: float = 0.22,
    bgm_path: Path | str | None = None,
    step_cards: list[dict[str, Any] | StepCard] | None = None,
    font_path: str | None = None,
) -> dict[str, Any]:
    """Wrap a local screen recording in a Tella-style studio canvas, preserving audio at -14 LUFS."""
    src = Path(input_path)
    out = Path(out_path)
    if not src.is_file() or not is_media(src):
        raise ValueError(f"input screen recording is missing or not valid media: {src}")
    if src.resolve() == out.resolve():
        raise ValueError("output path must not overwrite the input file")
    if pip_corner not in CORNERS:
        raise ValueError(f"pip_corner must be one of {CORNERS}")
    if not 0.1 <= pip_scale <= 0.45:
        raise ValueError("pip_scale must be between 0.1 and 0.45")

    pip = Path(pip_video) if pip_video else None
    if pip is not None and (not pip.is_file() or not is_media(pip)):
        raise ValueError(f"pip video is missing or not valid media: {pip}")
    bgm = Path(bgm_path) if bgm_path else None
    if bgm is not None and (not bgm.is_file() or not is_media(bgm)):
        raise ValueError(f"bgm audio is missing or not valid media: {bgm}")

    events = [ev if isinstance(ev, ZoomEvent) else ZoomEvent.model_validate(ev) for ev in (zoom_events or ())]
    events.sort(key=lambda e: e.t_s)
    cards_in = [c if isinstance(c, StepCard) else StepCard.model_validate(c) for c in (step_cards or ())]

    info = probe(src)
    num, den = map(int, info["fps"].split("/"))
    fps_f = num / den
    fps = max(1, round(fps_f))
    total_frames = int(info["frames"])
    duration_s = total_frames / fps

    out_w, out_h = size if size is not None else ASPECT_SIZES[aspect]
    if out_w % 2 or out_h % 2 or out_w < 64 or out_h < 64:
        raise ValueError(f"output size must be even integers >= 64, got {out_w}x{out_h}")

    # Screen window geometry inside canvas (clean padding + rounded corners)
    pad_x = round(out_w * (0.06 if out_w >= out_h else 0.05))
    pad_y = round(out_h * (0.07 if out_w >= out_h else 0.16))
    avail_w = max(32, (out_w - 2 * pad_x) // 2 * 2)
    avail_h = max(32, (out_h - 2 * pad_y) // 2 * 2)
    src_ar = info["width"] / max(1, info["height"])
    if avail_w / avail_h > src_ar:
        win_h = avail_h
        win_w = max(32, round(win_h * src_ar / 2) * 2)
    else:
        win_w = avail_w
        win_h = max(32, round(win_w / src_ar / 2) * 2)
    wx = (out_w - win_w) // 2
    wy = (out_h - win_h) // 2
    radius = max(8, round(min(win_w, win_h) * 0.032))
    win_mask = _rounded_mask(win_w, win_h, radius)
    win_mask3 = win_mask[..., None]
    inv_win_mask3 = 1.0 - win_mask3

    # Build static background canvas
    if bg_style == "blur":
        first = next(decode(src, out_w, out_h, count=1, fit="cover"), None)
        if first is not None:
            k = max(31, (min(out_w, out_h) // 12) | 1)
            bg_base = cv2.GaussianBlur(first, (k, k), 0)
            bg_base = np.clip(bg_base.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
        else:
            bg_base = _gradient_canvas(out_w, out_h)
    else:
        bg_base = _gradient_canvas(out_w, out_h)
    canvas_with_shadow = _apply_drop_shadow(bg_base, wx, wy, win_mask)

    # Precompute PiP mask & geometry
    has_bottom_cards = any(c.position == "bottom" for c in cards_in)
    pip_box = _pip_rect(out_w, out_h, pip_corner, pip_scale, has_bottom_cards) if pip else None
    pip_mask3: np.ndarray | None = None
    pip_inv3: np.ndarray | None = None
    pip_border_mask: np.ndarray | None = None
    if pip_box is not None:
        _, _, pw, ph = pip_box
        pm = _circle_mask(pw, ph) if pip_shape == "circle" else _rounded_mask(pw, ph, max(8, pw // 6))
        pip_mask3 = pm[..., None]
        pip_inv3 = 1.0 - pip_mask3
        ring = cv2.dilate((pm > 0.5).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) - (pm > 0.5).astype(np.uint8)
        pip_border_mask = ring > 0

    # Prepare CardLayers (WCAG >= 4.5:1 solved on representative canvas frames)
    card_layers: list[tuple[Card, CardLayer]] = []
    if cards_in:
        tl_cards = []
        for sc in cards_in:
            f0 = max(0, min(total_frames - 1, round(sc.start_s * fps)))
            f1 = max(f0, min(total_frames - 1, round(sc.end_s * fps) - 1))
            tl_cards.append(Card(text=sc.text, first=f0, last=f1, position=sc.position, backing=sc.backing, size=0.055))
        dummy_tl = Timeline(
            width=out_w,
            height=out_h,
            fps=fps,
            total_frames=total_frames,
            cuts=(Cut(id="screen", first=0, last=total_frames - 1, source=src),),
            cards=tuple(tl_cards),
        )
        # Solve each card against both the dark canvas and bright worst-case window pixels so WCAG >= 4.5 always holds
        sample_dark = canvas_with_shadow
        sample_bright = canvas_with_shadow.copy()
        sample_bright[wy:wy + win_h, wx:wx + win_w] = 245
        for c in tl_cards:
            layer = CardLayer(c, dummy_tl, font_path)
            layer.solve([sample_dark, sample_bright])
            card_layers.append((c, layer))

    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        audio_file, audio_info = _prepare_audio(src, int(info["channels"]), duration_s, bgm, tmp)
        # Verify audio duration tolerance before encoding
        if audio_file is not None:
            got_s = audio_seconds(audio_file)
            if abs(got_s - duration_s) > Encoder.AUDIO_TOLERANCE_S:
                fitted = tmp / "fitted_audio.wav"
                run([
                    tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
                    "-i", str(audio_file), "-af", f"apad,atrim=end={duration_s:.6f}",
                    "-ac", "2", "-ar", "48000", "-c:a", "pcm_s24le", str(fitted),
                ], out=fitted)
                audio_file = fitted

        pip_iter = None
        if pip is not None and pip_box is not None:
            _, _, pw, ph = pip_box
            pip_iter = decode(pip, pw, ph, fit="cover")

        last_pip: np.ndarray | None = None
        zoom_samples: list[float] = []
        try:
            with Encoder(part, out_w, out_h, fps, audio=audio_file, frames=total_frames) as enc:
                for idx, raw_frame in enumerate(decode(src, info["width"], info["height"])):
                    if idx >= total_frames:
                        break
                    t_s = idx / fps
                    z, cx, cy = evaluate_zoom(t_s, events)
                    zoom_samples.append(z)
                    win_img = crop_zoom_frame(raw_frame, win_w, win_h, z, cx, cy)
                    frame = canvas_with_shadow.copy()
                    roi = frame[wy:wy + win_h, wx:wx + win_w]
                    blended = win_img.astype(np.float32) * win_mask3 + roi.astype(np.float32) * inv_win_mask3
                    frame[wy:wy + win_h, wx:wx + win_w] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)

                    if pip_box is not None and pip_mask3 is not None and pip_inv3 is not None:
                        if pip_iter is not None:
                            nxt = next(pip_iter, None)
                            if nxt is not None:
                                last_pip = nxt
                        if last_pip is not None:
                            px, py, pw, ph = pip_box
                            proi = frame[py:py + ph, px:px + pw]
                            pblend = last_pip.astype(np.float32) * pip_mask3 + proi.astype(np.float32) * pip_inv3
                            comp = np.clip(np.rint(pblend), 0, 255).astype(np.uint8)
                            if pip_border_mask is not None:
                                comp[pip_border_mask] = 240
                            frame[py:py + ph, px:px + pw] = comp

                    for c, layer in card_layers:
                        if c.first <= idx <= c.last:
                            layer.draw(frame, idx)

                    enc.write(frame.tobytes())
            if pip_iter is not None:
                pip_iter.close()
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)

    out_info = probe(out)
    return {
        "output": str(out),
        "sha256": sha256_file(out),
        "width": out_info["width"],
        "height": out_info["height"],
        "fps": fps,
        "frames": out_info["frames"],
        "duration_s": round(duration_s, 3),
        "aspect": aspect,
        "bg_style": bg_style,
        "zoom_events_count": len(events),
        "max_zoom_applied": round(max(zoom_samples, default=1.0), 3),
        "pip_enabled": pip is not None,
        "pip_box": list(pip_box) if pip_box is not None else None,
        "cards_count": len(card_layers),
        "audio_mode": audio_info["audio_mode"],
        "audio": audio_info,
        "output_audio_channels": int(out_info["channels"]),
    }


def _parse_size(spec: str | None) -> tuple[int, int] | None:
    if not spec:
        return None
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"invalid --size {spec!r}, expected WIDTHxHEIGHT")
    return int(parts[0]), int(parts[1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft screen", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", type=Path, help="local screen recording MP4")
    ap.add_argument("-o", "--out", type=Path, required=True, help="output MP4 path")
    ap.add_argument("--aspect", choices=("16:9", "9:16"), default="16:9")
    ap.add_argument("--size", help="optional custom WIDTHxHEIGHT override")
    ap.add_argument("--bg", choices=("gradient", "blur"), default="gradient")
    ap.add_argument("--zoom-events", type=Path, help="JSON list of {t_s, cx, cy, zoom, hold_s}")
    ap.add_argument("--pip", type=Path, help="optional webcam PiP MP4")
    ap.add_argument("--pip-shape", choices=("circle", "rounded"), default="circle")
    ap.add_argument("--pip-corner", choices=CORNERS, default="bottom-right")
    ap.add_argument("--pip-scale", type=float, default=0.22)
    ap.add_argument("--bgm", type=Path, help="optional background music (ducked under original audio)")
    ap.add_argument("--cards", type=Path, help="optional JSON list of {text, start_s, end_s, position?, backing?}")
    ap.add_argument("--report", type=Path, help="optional JSON path to save composition report")
    a = ap.parse_args(argv)
    try:
        zoom_ev = json.loads(a.zoom_events.read_text(encoding="utf-8")) if a.zoom_events else None
        step_cards = json.loads(a.cards.read_text(encoding="utf-8")) if a.cards else None
        res = compose_screen(
            a.input,
            a.out,
            aspect=a.aspect,
            size=_parse_size(a.size),
            bg_style=a.bg,
            zoom_events=zoom_ev,
            pip_video=a.pip,
            pip_shape=a.pip_shape,
            pip_corner=a.pip_corner,
            pip_scale=a.pip_scale,
            bgm_path=a.bgm,
            step_cards=step_cards,
        )
        if a.report:
            a.report.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(a.report, res)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
