import cv2
import numpy as np
import pytest
from conftest import moving, needs_ffmpeg

from framecraft.media import decode, probe, read_image, write_image
from framecraft.post.master_assembler import Cut, Timeline
from framecraft.qa.vqa_gate import Thresholds, compare, detect_frozen_background, duplicate_frames, main, psnr, run_gate, split_by_camera, ssim, static_runs

W, H = 180, 320
T = Thresholds(width=W, height=H)
LOUD = "aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*440*t):s=48000"
CANCEL = "aevalsrc=0.2*sin(2*PI*440*t)|-0.2*sin(2*PI*440*t):s=48000"
CLIP = "aevalsrc=0.99*sin(2*PI*440*t)|0.99*sin(2*PI*440*t):s=48000"


def test_cjk_path_round_trip(tmp_path):
    im = np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)
    p = tmp_path / "關鍵幀 測試.png"
    write_image(p, im)
    assert (read_image(p) == im).all()
    p.write_bytes(b"")
    with pytest.raises(ValueError, match="cannot decode"):
        read_image(p)


def test_ssim_and_psnr_reference_values():
    skimage = pytest.importorskip("skimage.metrics")
    rng = np.random.default_rng(1)
    a = cv2.GaussianBlur(rng.integers(0, 255, (120, 90), np.uint8), (0, 0), 2)
    b = np.clip(a + rng.normal(0, 8, a.shape), 0, 255).astype(np.uint8)
    want = skimage.structural_similarity(a, b, gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=255)
    assert ssim(a, b) == pytest.approx(want, abs=1e-3)
    assert psnr(a, b) == pytest.approx(skimage.peak_signal_noise_ratio(a, b, data_range=255))
    assert ssim(a, a) == pytest.approx(1) and psnr(a, a) == 100


def test_static_runs_sees_drift_as_motion_and_noise_as_static():
    rng = np.random.default_rng(2)
    base = np.full((40, 40), 100.0)
    noise = np.stack([base + rng.normal(0, 0.3, base.shape) for _ in range(30)]).round().astype(np.uint8)
    assert static_runs(noise, 24, 0.6) == [(0, 29)] and static_runs(noise[:24], 24, 0.6) == []
    drift = np.stack([base + i * 0.1 for i in range(60)]).astype(np.uint8)
    assert static_runs(drift, 24, 0.6) == []


def test_duplicate_frames_finds_a_stuck_frame():
    g = np.stack([f[..., 0] for f in moving(10, W, H)])
    g[5] = g[4]
    assert duplicate_frames(g, 0.02, 0.05) == [5] and duplicate_frames(g[:1], 0.02, 0.05) == []


@needs_ffmpeg
def test_good_film_passes(make_video):
    v = make_video(moving(36, W, H), audio=LOUD)
    r = run_gate(v, T.model_copy(update={"total_frames": 36}))
    assert r["fails"] == [] and r["frames"] == 36 and abs(r["mono_loss_lu"]) < 0.5
    assert main([str(v), "--size", f"{W}x{H}"]) == 0


@needs_ffmpeg
def test_each_defect_is_reported(make_video):
    f = moving(60, W, H)
    f[10:14] = [np.zeros_like(f[0])] * 4
    f[20:50] = [f[20]] * 30
    r = run_gate(make_video(f, audio=CANCEL), T.model_copy(update={"total_frames": 61}))
    assert r["black"] == [10, 11, 12, 13] and r["static"] == [(20, 49)] and r["mono_loss_lu"] > 20
    text = " ".join(r["fails"])
    for part in ("expected 61", "static", "black", "duplicate", "channels cancel"):
        assert part in text


@needs_ffmpeg
def test_format_audio_and_peak_failures(make_video):
    f = moving(24, W, H)
    silent = " ".join(run_gate(make_video(f, fps=30), Thresholds())["fails"])
    assert all(p in silent for p in ("size", "frame rate", "no audio"))
    loud = " ".join(run_gate(make_video(f, audio=CLIP), T)["fails"])
    assert all(p in loud for p in ("loudness", "true peak", "mono peak"))


@needs_ffmpeg
def test_reference_comparison(make_video):
    f = moving(8, W, H)
    a = make_video(f)
    assert compare(a, a, T)["bad_frames"] == []
    g = [x.copy() for x in f]
    g[3] = 255 - g[3]
    assert compare(a, make_video(g), T)["bad_frames"] == [3]
    with pytest.raises(ValueError, match="differ"):
        compare(a, make_video(f[:7]), T)


@needs_ffmpeg
def test_decode_ranges_and_broken_file(make_video, tmp_path):
    v = make_video(moving(10, W, H))
    everything = list(decode(v, W, H))
    part = list(decode(v, W, H, start=3, count=4))
    assert len(everything) == 10 and len(part) == 4 and (part[0] == everything[3]).all()
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    for fn in (probe, lambda p: list(decode(p, W, H))):
        with pytest.raises(RuntimeError):
            fn(bad)


# ---------- frozen background ----------
def scene(n, *, still=True, flat=False, pulses=(), size=(H, W)):
    """A moving subject in front of a wall. pulses: frames where the whole wall jumps by 3 gray levels, as after a re-encoded block."""
    h, w = size
    rng = np.random.default_rng(4)
    wall = np.kron(rng.integers(50, 190, (h // 16 + 1, (w + 4 * n) // 16 + 1), np.uint8), np.ones((16, 16), np.uint8))[:h, :w + 4 * n]
    wall = np.full_like(wall, 90) if flat else wall
    out = []
    for i in range(n):
        f = wall[:, 0 if still else 3 * i:][:, :w].astype(np.int16) + (3 if i in pulses else 0)
        x = w // 3 + (2 * i) % (w // 4)
        f[h // 3:2 * h // 3, x:x + w // 6] = 235
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return np.stack(out)


def test_frozen_background_behind_a_moving_subject():
    g = scene(40)
    assert static_runs(g, 24, 0.6) == []  # the old check is blind to it
    assert detect_frozen_background(g, 24) == [(0, 39)] and detect_frozen_background(g, 40) == []
    assert detect_frozen_background(scene(40, still=False), 24) == []
    assert detect_frozen_background(scene(40, flat=True), 24) == []  # an empty wall cannot be judged


@pytest.mark.parametrize("pulses, runs", [
    ((8, 16, 24, 32), [(0, 39)]),                  # one frame per small group of pictures
    ((18, 19, 20, 21), [(0, 39)]),                 # four frames, then back to the same picture: still frozen
    ((18, 19, 20, 21, 22), []),                    # five frames: two runs, each too short
    (tuple(range(0, 40, 2)), [(0, 38)])])          # flicker between two pictures is not motion
def test_encoder_pulses_do_not_hide_a_frozen_background(pulses, runs):
    assert detect_frozen_background(scene(40, pulses=pulses), 24) == runs


def test_frozen_background_after_a_live_start():
    g = np.concatenate([scene(20, still=False), scene(40)])
    (a, b), = detect_frozen_background(g, 24)
    assert abs(a - 20) <= 5 and b == 59


@needs_ffmpeg
def test_gate_reports_a_frozen_background_on_the_encoded_film(make_video):
    film = [np.repeat(f[..., None], 3, 2) for f in scene(36, size=(640, 360))]
    v = make_video(film, audio=LOUD)
    t = Thresholds(width=360, height=640)
    r = run_gate(v, t)
    assert r["frozen_background"] == [(0, 35)] and "background frozen" in " ".join(r["fails"])
    assert run_gate(v, t.model_copy(update={"max_frozen_bg_s": 0}))["fails"] == []


@needs_ffmpeg
def test_a_locked_shot_warns_where_a_moving_one_fails(make_video, tmp_path):
    film = [np.repeat(f[..., None], 3, 2) for f in scene(36, size=(640, 360))]
    v, t = make_video(film, audio=LOUD), Thresholds(width=360, height=640)

    def timeline(*cameras):
        edges = np.linspace(0, 36, len(cameras) + 1).astype(int).tolist()
        cuts = [Cut(id=f"c{i}", first=a, last=b - 1, source=v, trim=a, camera=c) for i, (a, b, c) in enumerate(zip(edges, edges[1:], cameras))]
        return Timeline(width=360, height=640, total_frames=36, cuts=cuts)

    assert "background frozen" in " ".join(run_gate(v, t, timeline=timeline("moving"))["fails"])
    r = run_gate(v, t, timeline=timeline("locked"))
    assert r["fails"] == [] and r["frozen_background"] == [] and "in a locked shot: [(0, 35)]" in r["warnings"][0]
    assert run_gate(v, t, timeline=timeline("moving", "locked"))["fails"] == []  # 18 loose frames are below the limit
    assert run_gate(v, t, timeline=timeline("moving", "moving", "moving", "moving", "locked"))["fails"] != []
    f = tmp_path / "t.json"
    f.write_text(timeline("locked").model_dump_json(), encoding="utf-8")
    assert main([str(v), "--size", "360x640", "--timeline", str(f)]) == 0 and main([str(v), "--size", "360x640"]) == 1


def test_split_by_camera():
    assert split_by_camera([(0, 39)], [(10, 39)], 10) == ([], [(0, 39)])
    assert split_by_camera([(0, 39)], [(11, 39)], 10) == ([(0, 39)], [])
