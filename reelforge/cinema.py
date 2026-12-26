"""Declarative cinematography camera grammar and deterministic backend compilers.

Exports `CameraGrammar(Quiet)` plus pure compilers for:
  - `compile_camera_prompt(spec)`: grounded film cinematography prompt clause (zero filler/hype)
  - `camera_to_canvas2d(spec, params)`: pure-CPU 2D affine/focal camera parameters for `canvas2d`
  - `camera_to_threejs(spec, params)`: backward-compatible 3D camera parameters for `threejs_fx`
"""
from __future__ import annotations

import math
from typing import Any, ClassVar, Literal

from pydantic import Field

from reelforge.backends.base import Quiet

ShotSize = Literal["ECU", "CU", "MCU", "MS", "WS", "EWS", "macro", "OTS", "POV"]
CameraAngle = Literal["eye_level", "low_angle", "high_angle", "dutch_tilt", "top_down"]
CameraTrajectory = Literal[
    "static",
    "dolly_in",
    "dolly_out",
    "truck_left",
    "truck_right",
    "orbit",
    "crane_up",
    "handheld",
    "rack_focus",
    "whip_pan",
]

_SHOT_SIZE_PHRASES: dict[ShotSize, str] = {
    "ECU": "extreme close-up",
    "CU": "close-up",
    "MCU": "medium close-up",
    "MS": "medium shot",
    "WS": "wide shot",
    "EWS": "extreme wide shot",
    "macro": "macro detail shot",
    "OTS": "over-the-shoulder shot",
    "POV": "first-person POV shot",
}

_ANGLE_PHRASES: dict[CameraAngle, str] = {
    "eye_level": "eye-level angle",
    "low_angle": "low-angle upward view",
    "high_angle": "high-angle downward view",
    "dutch_tilt": "dutch-tilt canted frame",
    "top_down": "top-down overhead view",
}

_TRAJECTORY_PHRASES: dict[CameraTrajectory, str] = {
    "static": "locked tripod frame",
    "dolly_in": "smooth slow dolly-in push",
    "dolly_out": "smooth slow dolly-out pull back",
    "truck_left": "smooth lateral truck left",
    "truck_right": "smooth lateral truck right",
    "orbit": "slow orbital camera arc",
    "crane_up": "rising crane-up sweep",
    "handheld": "organic handheld camera sway",
    "rack_focus": "shallow-depth rack-focus pull",
    "whip_pan": "kinetic whip-pan sweep",
}

_KEN_BURNS_MOTION_MAP: dict[CameraTrajectory, str] = {
    "static": "push_in",
    "dolly_in": "push_in",
    "dolly_out": "pull_out",
    "truck_left": "pan_lr",
    "truck_right": "pan_lr",
    "orbit": "parallax_depth",
    "crane_up": "parallax_depth",
    "handheld": "push_in",
    "rack_focus": "push_in",
    "whip_pan": "pan_lr",
}

_STORYBOARD_MOVE_MAP: dict[CameraTrajectory, str] = {
    "static": "dolly_in",
    "dolly_in": "dolly_in",
    "dolly_out": "dolly_out",
    "truck_left": "pan_left",
    "truck_right": "pan_right",
    "orbit": "pan_right",
    "crane_up": "crane",
    "handheld": "tilt_up",
    "rack_focus": "dolly_in",
    "whip_pan": "pan_right",
}


class CameraGrammar(Quiet):
    """Structured cinematography specification serialized quietly for v1.3 compatibility."""

    shot_size: ShotSize = "MS"
    angle: CameraAngle = "eye_level"
    trajectory: CameraTrajectory = "static"
    focal_mm: int = Field(default=35, ge=14, le=135)
    NEW: ClassVar[frozenset[str]] = frozenset({"shot_size", "angle", "trajectory", "focal_mm"})


def compile_camera_prompt(spec: CameraGrammar) -> str:
    """Compile a CameraGrammar into a concrete, filler-free cinematography prompt clause."""
    size_txt = _SHOT_SIZE_PHRASES[spec.shot_size]
    angle_txt = _ANGLE_PHRASES[spec.angle]
    traj_txt = _TRAJECTORY_PHRASES[spec.trajectory]
    if spec.focal_mm <= 24:
        lens_txt = f"{spec.focal_mm}mm wide-angle lens"
    elif spec.focal_mm >= 85:
        lens_txt = f"{spec.focal_mm}mm telephoto lens"
    else:
        lens_txt = f"{spec.focal_mm}mm lens"
    return f"{size_txt}, {angle_txt}, {traj_txt}, {lens_txt}"


def camera_to_canvas2d(spec: CameraGrammar, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compile CameraGrammar into validated Canvas2DSpec params without mutating the caller dict."""
    out: dict[str, Any] = dict(params or {})
    out["camera_spec"] = spec.model_dump(mode="json")
    out["focal_mm"] = spec.focal_mm
    mode = out.get("mode", "flat_infographic")
    if mode == "ken_burns_25d" and "motion" not in out:
        out["motion"] = _KEN_BURNS_MOTION_MAP[spec.trajectory]
    if mode == "flat_infographic" and out.get("variant") == "storyboard_animatic":
        out["camera_move"] = _STORYBOARD_MOVE_MAP[spec.trajectory]
    return out


def _focal_to_fov_deg(focal_mm: int, shot_size: ShotSize) -> float:
    """Full-frame 24 mm vertical sensor focal length to perspective vertical FOV in degrees."""
    base_fov = 2.0 * math.degrees(math.atan(24.0 / (2.0 * max(14, focal_mm))))
    if shot_size in ("ECU", "macro"):
        base_fov *= 0.82
    elif shot_size in ("WS", "EWS"):
        base_fov *= 1.15
    return round(max(10.0, min(95.0, base_fov)), 2)


def camera_to_threejs(spec: CameraGrammar, params: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compile CameraGrammar into backward-compatible Three.js SceneSpec params."""
    out: dict[str, Any] = dict(params or {})
    existing_cam = dict(out.get("camera") or {})

    # Angle defaults (height, pitch tilt, Dutch roll)
    angle_map: dict[CameraAngle, tuple[float, float, float]] = {
        "eye_level": (0.9, 0.0, 0.0),
        "low_angle": (0.15, 10.0, 0.0),
        "high_angle": (2.4, -12.0, 0.0),
        "dutch_tilt": (0.9, 0.0, 12.0),
        "top_down": (3.6, -25.0, 0.0),
    }
    height, tilt_deg, roll_deg = angle_map[spec.angle]

    # Trajectory defaults (orbit_deg, spin_deg, dolly, extra_height, extra_roll)
    traj_map: dict[CameraTrajectory, tuple[float, float, float, float, float]] = {
        "static": (0.0, 12.0, 0.0, 0.0, 0.0),
        "dolly_in": (8.0, 24.0, 0.28, 0.0, 0.0),
        "dolly_out": (8.0, 24.0, -0.25, 0.0, 0.0),
        "truck_left": (-42.0, 20.0, 0.05, 0.0, 0.0),
        "truck_right": (42.0, 20.0, 0.05, 0.0, 0.0),
        "orbit": (90.0, 40.0, 0.10, 0.0, 0.0),
        "crane_up": (18.0, 24.0, 0.15, 0.9, 0.0),
        "handheld": (16.0, 18.0, 0.08, 0.0, 3.0),
        "rack_focus": (10.0, 20.0, 0.18, 0.0, 0.0),
        "whip_pan": (110.0, 60.0, 0.05, 0.0, 0.0),
    }
    orbit_deg, spin_deg, dolly, dh, dr = traj_map[spec.trajectory]

    if spec.shot_size in ("ECU", "macro"):
        dolly = min(0.45, dolly + 0.12)
    elif spec.shot_size in ("WS", "EWS"):
        dolly = max(-0.45, dolly - 0.08)

    cam: dict[str, Any] = {
        "orbit_deg": max(-360.0, min(360.0, orbit_deg)),
        "spin_deg": max(-1080.0, min(1080.0, spin_deg)),
        "dolly": round(max(-0.5, min(0.5, dolly)), 3),
        "height": round(max(0.0, min(4.0, height + dh)), 3),
        "fov_deg": _focal_to_fov_deg(spec.focal_mm, spec.shot_size),
        "tilt_deg": round(max(-60.0, min(60.0, tilt_deg)), 2),
        "roll_deg": round(max(-45.0, min(45.0, roll_deg + dr)), 2),
        **existing_cam,
    }
    out["camera"] = cam
    return out
