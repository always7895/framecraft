import cv2
import numpy as np
import pytest
from conftest import moving, needs_ffmpeg

from framecraft.media import decode, probe, read_image, write_image
from framecraft.qa.vqa_gate import Thresholds, compare, duplicate_frames, main, psnr, run_gate, ssim, static_runs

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
