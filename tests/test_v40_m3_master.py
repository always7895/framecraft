"""M3 (v4.0.0) zero-GPU CI verification suite:
1. `behind_subject` sandwich compositor + dual hard gates (Cases A/B/C/D red-team suite) in BOTH assemble() & structure_gate()
2. Stage 3.5 per-shot SeedVR2 / Real-ESRGAN / Practical-RIFE frame conservation (zero cross-cut ghosting, L1 commercial-safe)
3. Foreground matting L1 (SAM 2 + BiRefNet) vs L3 (MatAnyone hard-locked forbidden) + SSRF/--no-local-gpu + semantic B-Roll auto-conform
4. Remotion Props Schema (`reelforge.remotion.props.v1`) alignment + zero core dependency bloat (strictly 5 core deps & 6 MCP tools)
"""
from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import reelforge
from reelforge.audio.words import Word, Words
from reelforge.backends.base import BackendError, JobSpec, Versioned, cache_key
from reelforge.export.opencut_remotion import to_remotion_props
from reelforge.mcp_server import TOOLS as MCP_TOOLS
from reelforge.media import Encoder, decode, probe
from reelforge.post import broll, enhance, matting
from reelforge.post.master_assembler import Card, Cut, Timeline, assemble
from reelforge.qa import structure_gate

ROOT = Path(__file__).resolve().parents[1]


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    h, w = frames[0].shape[:2]
    with Encoder(path, w, h, fps, frames=len(frames)) as enc:
        for f in frames:
            enc.write(f.tobytes())
    return path


def _make_bg_and_matte(
    tmp_path: Path,
    tag: str,
    *,
    w: int = 360,
    h: int = 640,
    n_frames: int = 24,
    bg_bgr: tuple[int, int, int] = (20, 24, 30),
    fg_bgr: tuple[int, int, int] = (40, 170, 240),
    matte_rect: tuple[int, int, int, int] | None = None,
) -> tuple[Path, Path]:
    """Generate deterministic moving background clip + aligned foreground matte video."""
    bg_frames: list[np.ndarray] = []
    matte_frames: list[np.ndarray] = []
    for i in range(n_frames):
        frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
        # Subtle background motion outside center so structure_gate hook/static checks stay lively
        stripe_x = (i * 12) % w
        cv2.rectangle(frame, (stripe_x, 0), (min(w - 1, stripe_x + 28), 64), (80, 95, 110), -1)
        m = np.zeros((h, w, 3), dtype=np.uint8)
        if matte_rect is not None:
            x0, y0, x1, y1 = matte_rect
            cv2.rectangle(frame, (x0, y0), (x1, y1), fg_bgr, -1)
            cv2.rectangle(m, (x0, y0), (x1, y1), (255, 255, 255), -1)
        bg_frames.append(frame)
        matte_frames.append(m)
    vp = _write_video(tmp_path / f"{tag}_clip.mp4", bg_frames)
    mp = _write_video(tmp_path / f"{tag}_matte.mp4", matte_frames)
    return vp, mp


# 1. behind_subject Dual Hard Gates (4 Red-Team Cases A/B/C/D)
def test_behind_subject_dual_hard_gates(tmp_path):
    # Karaoke captions MUST NEVER be allowed on layer="behind_subject"
    words_p = tmp_path / "words.json"
    words_p.write_text(
        Words(
            timing_source="manual",
            words=(
                Word(word="Hello", start_s=0.1, end_s=0.5, segment_id="s1"),
                Word(word="World", start_s=0.5, end_s=0.9, segment_id="s1"),
            ),
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="karaoke accessibility captions must stay on layer='top'"):
        Card(mode="karaoke", words=words_p, first=0, last=20, layer="behind_subject")

    # Case A (90% Occlusion Attack): subject covers almost entire center title -> MUST FAIL assemble() AND structure_gate()
    vp_a, mp_a = _make_bg_and_matte(tmp_path, "case_a", matte_rect=(20, 220, 340, 420))
    tl_a = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_a, matte=mp_a),),
        cards=(Card(text="BIG TITLE", first=0, last=23, position="center", size=0.12, backing="box", layer="behind_subject"),),
    )
    with pytest.raises(ValueError, match="behind_subject|contrast"):
        assemble(tl_a, tmp_path / "case_a_out.mp4")
    # Independent check in structure_gate even if someone bypasses assemble()
    sg_a = structure_gate.run_gate(vp_a, timeline=tl_a)
    assert sg_a["verdict"] == "FAIL" and any("behind_subject" in f for f in sg_a["fails"])

    # Case B (Multi-Line Amputation Attack): Line 1 100% visible, Line 2 ~95% occluded -> MUST FAIL per-line >= 50% gate
    # SafeArea center for 360x640 (top=0.12, bottom=0.20) is y~294: Line 1 sits ~245..285, Line 2 sits ~300..345
    vp_b, mp_b = _make_bg_and_matte(tmp_path, "case_b", matte_rect=(10, 296, 350, 420))
    tl_b = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_b, matte=mp_b),),
        cards=(Card(text="TOP LINE\nHIDDEN LINE", first=0, last=23, position="center", size=0.10, backing="box", layer="behind_subject"),),
    )
    with pytest.raises(ValueError, match="per-line visible area|visible area"):
        assemble(tl_b, tmp_path / "case_b_out.mp4")
    sg_b = structure_gate.run_gate(vp_b, timeline=tl_b)
    assert sg_b["verdict"] == "FAIL" and any("per-line visible area" in f or "visible area" in f for f in sg_b["fails"])

    # Case C (Pure-Background Low Contrast Attack): unoccluded text in middle-gray #777777 over bright white pure bg -> MUST FAIL WCAG
    vp_c, mp_c = _make_bg_and_matte(tmp_path, "case_c", bg_bgr=(250, 250, 250), matte_rect=(165, 290, 195, 350))
    tl_c = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_c, matte=mp_c),),
        cards=(Card(text="LOW CONTRAST", first=0, last=23, position="center", size=0.10, color="#777777", backing="outline", layer="behind_subject"),),
    )
    with pytest.raises(ValueError, match="cannot reach contrast"):
        assemble(tl_c, tmp_path / "case_c_out.mp4")

    # Case D (Valid Behind-Subject Title + Top Karaoke Captions): ~18% subject overlap in middle of wide title,
    # unoccluded pure-background pixels have high contrast, AND foreground pixels stay 100% clean (no text bleed over subject)
    fg_color = (40, 170, 240)
    vp_d, mp_d = _make_bg_and_matte(tmp_path, "case_d", bg_bgr=(18, 22, 28), fg_bgr=fg_color, matte_rect=(168, 250, 192, 340))
    tl_d = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_d, matte=mp_d),),
        cards=(
            Card(text="SOLAR POWER", first=0, last=23, position="center", size=0.10, color="#FFFFFF", backing="box", layer="behind_subject"),
            Card(mode="karaoke", words=words_p, first=0, last=23, position="bottom", size=0.07, backing="box", layer="top"),
        ),
    )
    out_d = tmp_path / "case_d_out.mp4"
    rep_d = assemble(tl_d, out_d)
    assert rep_d["frames"] == 24
    bs_card = rep_d["cards"][0]
    assert bs_card["layer"] == "behind_subject" and bs_card["visible_p10"] >= 0.60 and bs_card["line_visible_p10"] >= 0.50

    # Verify foreground subject center pixel (180, 294) stays close to fg_bgr (NOT overwritten by white title text!)
    decoded_d = list(decode(out_d, 360, 640))
    subj_px = decoded_d[12][294, 180].astype(np.int32)
    assert np.max(np.abs(subj_px - np.array(fg_color, dtype=np.int32))) < 25, f"title bled onto foreground subject: {subj_px}"

    # Verify independent structure_gate passes behind_subject visibility AND contrast
    bs_audit = structure_gate.behind_subject_audit(tl_d)
    assert len(bs_audit) == 1 and bs_audit[0]["ok"] is True
    tc_d = structure_gate.text_contrast(out_d, tl_d)
    assert tc_d["center"] is not None and tc_d["center"] >= 4.5
    assert tc_d["bottom"] is not None and tc_d["bottom"] >= 4.5


# 2. Stage 3.5 Per-Shot VFI + Upscale Frame Conservation & L1 Commercial Safety
def test_stage35_vfi_and_upscale_frame_conservation(tmp_path, monkeypatch):
    # Create a low-res 12-frame 12fps source clip
    frames_12 = [np.full((120, 90, 3), (30 + i * 10, 60, 90), dtype=np.uint8) for i in range(12)]
    src_clip = _write_video(tmp_path / "raw_shot.mp4", frames_12, fps=12)

    # Mock worker returns an upscaled 240x180 clip for upscale and a 24-frame 24fps clip for RIFE VFI
    up_bytes = _write_video(
        tmp_path / "mock_up.mp4",
        [np.full((240, 180, 3), (30 + i * 10, 60, 90), dtype=np.uint8) for i in range(12)],
        fps=12,
    ).read_bytes()
    vfi_bytes = _write_video(
        tmp_path / "mock_vfi.mp4",
        [np.full((240, 180, 3), (30 + i * 5, 60, 90), dtype=np.uint8) for i in range(24)],
        fps=24,
    ).read_bytes()

    class EnhHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = vfi_bytes if "rife" in self.path else up_bytes
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), EnhHandler)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        up = enhance.SeedVR2UpscaleAdapter(base)
        esr = enhance.RealESRGANUpscaleAdapter(base)
        vfi = enhance.PracticalRIFEAdapter(base)
        assert up.rights()["commercial_use"] == "allowed" and esr.rights()["commercial_use"] == "allowed" and vfi.rights()["commercial_use"] == "allowed"

        out_clip = tmp_path / "shot_enhanced.mp4"
        res = enhance.enhance_shot_clip(
            src_clip,
            out_clip,
            target_width=180,
            target_height=240,
            target_fps=24,
            target_frames=24,
            scale=2,
            vfi_fps=24,
            upscale_adapter=up,
            vfi_adapter=vfi,
        )
        assert res["status"] == "HOLD" and res["frames"] == 24 and res["fps"] == "24/1"
        assert res["width"] == 180 and res["height"] == 240 and len(res["steps"]) == 2
        assert probe(out_clip)["frames"] == 24

        # Verify --no-local-gpu blocks local loopback enhance adapters
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        with pytest.raises(BackendError, match="local loopback worker blocked"):
            enhance.SeedVR2UpscaleAdapter(base)
    finally:
        srv.shutdown()
        srv.server_close()


# 3. Foreground Matting L1/L3 Locks + Semantic B-Roll Auto-Conform
def test_matting_l1_l3_locks_and_semantic_broll_auto_conform(tmp_path, monkeypatch):
    vp, mp = _make_bg_and_matte(tmp_path, "mat_src", w=120, h=160, n_frames=12)
    matte_bytes = mp.read_bytes()

    class MatteHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(matte_bytes)))
            self.end_headers()
            self.wfile.write(matte_bytes)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MatteHandler)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        l1 = matting.SAM2BiRefNetMatteAdapter(base).extract_matte(vp, tmp_path / "m_l1.mp4", fps=24)
        assert l1["rights"]["tier"] == "L1" and l1["rights"]["commercial_use"] == "allowed" and l1["status"] == "HOLD"

        l3 = matting.MatAnyoneMatteAdapter(base).extract_matte(vp, tmp_path / "m_l3.mp4", fps=24)
        assert l3["rights"]["tier"] == "L3" and l3["rights"]["commercial_use"] == "forbidden" and l3["rights"]["license_id"] == "S-Lab-1.0"

        # Metadata IP & --no-local-gpu blocked
        meta_ip = ".".join(["169", "254", "169", "254"])
        with pytest.raises(BackendError):
            matting.SAM2BiRefNetMatteAdapter(f"https://{meta_ip}")
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        with pytest.raises(BackendError, match="local loopback worker blocked"):
            matting.SAM2BiRefNetMatteAdapter(base)
    finally:
        srv.shutdown()
        srv.server_close()

    # Semantic B-Roll matching + auto_conform on a 30fps B-Roll clip
    talk = _write_video(tmp_path / "talk.mp4", [np.full((160, 120, 3), 80, dtype=np.uint8) for _ in range(144)], fps=24)
    br_city = _write_video(tmp_path / "random_city.mp4", [np.full((160, 120, 3), 120, dtype=np.uint8) for _ in range(48)], fps=24)
    br_solar_30 = _write_video(tmp_path / "solar_battery_roof.mp4", [np.full((160, 120, 3), 180, dtype=np.uint8) for _ in range(60)], fps=30)
    tl = Timeline(width=120, height=160, fps=24, total_frames=144, cuts=(Cut(id="talk_01", first=0, last=143, source=talk),))
    out_tl, rep = broll.insert_broll(
        tl,
        [br_city, br_solar_30],
        min_talk_s=5.0,
        protect_head_s=1.5,
        insert_s=2.0,
        keywords=["solar", "battery"],
        auto_conform=True,
        work_dir=tmp_path / "broll_cache",
    )
    assert len(rep) == 1
    assert "solar_battery_roof" in rep[0]["broll"] and rep[0]["semantic_score"] >= 2 and rep[0]["auto_conformed"] is True
    assert out_tl.total_frames == 144 and len(out_tl.cuts) == 3
    # 0-frame lip-sync offset invariant strictly preserved
    assert out_tl.cuts[2].trim == out_tl.cuts[0].frames + out_tl.cuts[1].frames


# 4. Remotion Props Schema Alignment & Zero Core Dependency Bloat
def test_remotion_props_schema_alignment_and_zero_core_dependency_bloat(tmp_path):
    vp, _ = _make_bg_and_matte(tmp_path, "rm", w=180, h=320, n_frames=24)
    tl = Timeline(
        width=180, height=320, fps=24, total_frames=24,
        cuts=(Cut(id="s1", first=0, last=23, source=vp),),
        cards=(Card(text="HELLO", first=0, last=23),),
    )
    props, _ = to_remotion_props(tl)
    assert props["schema"] == "reelforge.remotion.props.v1"
    comp_tsx = (ROOT / "reelforge" / "backends" / "web_renderer" / "remotion_template" / "src" / "Composition.tsx").read_text(encoding="utf-8")
    for token in ("ReelForgeTimelineProps", "reelforge.remotion.props.v1", "ReelForgeShort", "calculateMetadata", "OffthreadVideo"):
        assert token in comp_tsx

    # Hard architectural locks
    assert reelforge.__version__ == "4.0.0"
    assert Versioned.SUPPORTED == 1
    assert len(MCP_TOOLS) == 6
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    deps = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert len(deps) == 5
    j = JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"})
    assert cache_key("procedural", j, None) == "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3"
    meta = json.loads((ROOT / "GITHUB_METADATA_BILINGUAL.json").read_text(encoding="utf-8"))
    assert meta["release"]["tag"] == "v4.0.0"
