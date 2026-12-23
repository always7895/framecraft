"""Clips, vertical crop, beats and covers, on films and music made here."""
import json
import wave

import cv2
import numpy as np
import pytest
from conftest import moving, needs_ffmpeg

from framecraft import cli
from framecraft.audio.words import Words
from framecraft.clip import beatsync, clipper, reframe
from framecraft.clip.faces import haar
from framecraft.media import decode, probe, read_image, run, tool
from framecraft.pipeline.autopilot import DEMO, Brief
from framecraft.pipeline.timing import ShotTime, resolve_timing
from framecraft.post import cover_picker

FPS = 24


def wav(path, x, rate=22050):
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def drums(bpm, seconds, first=0.0, rate=22050):
    """A kick on every beat and a quiet hi-hat between beats. Returns (samples, times of the kicks)."""
    rng, x, times = np.random.default_rng(3), np.zeros(round(seconds * rate)), np.arange(first, seconds - 0.05, 60 / bpm)
    s = np.arange(round(0.2 * rate)) / rate
    kick, hat = 0.8 * np.sin(2 * np.pi * (50 * s + 5 * (1 - np.exp(-s * 30)))) * np.exp(-s * 18), 0.12 * rng.standard_normal(len(s)) * np.exp(-s * 70)
    for t in times:
        for sound, at in ((kick, t), (hat, t + 30 / bpm)):
            a = round(at * rate)
            x[a:a + len(s)] += sound[:max(0, len(x) - a)]
    return x, times


# ---------- clips ----------
@pytest.fixture(scope="session")
def long_film(make_video):
    """24 s, a new picture every 4 s, loud from 8 to 12 s and less loud from 18 to 21 s."""
    frames = [f for k in range(6) for f in np.roll(np.array(moving(96, 320, 180, start=0)), 37 * k, axis=3) * np.uint8(1) // (1 + k % 2) + 9 * k]
    return make_video([f.astype(np.uint8) for f in frames], FPS, audio="aevalsrc='sin(2*PI*300*t)*(0.01+0.5*between(t,8,12)+0.2*between(t,18,21))'")


@needs_ffmpeg
def test_clip_finds_the_loud_parts_and_cuts_them_exactly(long_film, tmp_path, capsys):
    assert cli.main(["clip", str(long_film), "--out", str(tmp_path / "片段"), "--count", "2", "--seconds", "4"]) == 0
    r = json.loads((tmp_path / "片段/clips_report.json").read_text(encoding="utf-8"))
    a, b = r["clips"]
    assert 7 <= a["start_s"] <= 9 and 11 <= a["end_s"] <= 13 and b["start_s"] < 21 and b["end_s"] > 18 and a["score"] >= b["score"] > 0
    assert a["end_s"] <= b["start_s"] or b["end_s"] <= a["start_s"]
    for c in (a, b):
        info = probe(tmp_path / "片段" / c["out_path"])
        assert abs(info["frames"] - (c["end_s"] - c["start_s"]) * FPS) <= 1 and info["audio_codec"] == "aac" and "dB" in c["reason"]
    assert r["forecast"]["status"] == "UNVERIFIED"
    # the first picture is the frame of the film at start_s
    got = next(iter(decode(tmp_path / "片段" / a["out_path"], 320, 180, count=1))).astype(int)
    want = next(iter(decode(long_film, 320, 180, start=round(a["start_s"] * FPS), count=1)))
    assert np.abs(got - want).mean() < 4
    capsys.readouterr()


@needs_ffmpeg
def test_clip_uses_words_and_never_cuts_through_one(make_video, tmp_path):
    film = make_video(moving(120, 160, 90) * 4, FPS)
    slow = [{"word": "calm", "start_s": t, "end_s": t + 0.4, "segment_id": "a", "line_idx": i} for i, t in enumerate(np.arange(0, 14, 1.5).tolist())]
    fast = [{"word": w, "start_s": 14.2 + 0.3 * i, "end_s": 14.45 + 0.3 * i, "segment_id": "b", "line_idx": 0} for i, w in enumerate(["the", "secret"] + ["words"] * 10)]
    words = Words(timing_source="manual", words=[*slow, *fast])
    r = clipper.clip(film, tmp_path, count=1, seconds=4, words=words, keywords=["secret"])
    (c,) = r["clips"]
    assert c["start_s"] < 14.5 and c["end_s"] > 16 and "secret" in c["reason"] and "words per second" in c["reason"]
    assert not any(w.start_s < t < w.end_s for w in words.words for t in (c["start_s"], c["end_s"]))


def test_keywords_are_whole_latin_words_and_run_across_chinese_characters():
    def words(*x):
        return Words(timing_source="manual", words=[{"word": w, "start_s": i, "end_s": i + 0.5, "segment_id": "a"} for i, w in enumerate(x)]).words
    assert clipper.keyword_times(words("show", "how,", "HOW"), ["how"]) == [(1, "how"), (2, "how")]
    assert clipper.keyword_times(words("這", "是", "秘", "密", "。A"), ["秘密"]) == [(2, "秘密")]


@needs_ffmpeg
def test_clip_copy_silence_and_errors(long_film, make_video, tmp_path, capsys):
    r = clipper.clip(long_film, tmp_path / "copy", count=1, seconds=4, copy=True)
    assert "keyframe" in r["notes"][0] and probe(tmp_path / "copy/clip_01.mp4")["codec"] == "h264"
    silent = make_video(moving(72, 160, 90))
    r = clipper.clip(silent, tmp_path / "silent", count=5, seconds=1)
    assert len(r["clips"]) < 5 and "without overlap" in r["notes"][0] and "no sound" in r["notes"][-1] and probe(tmp_path / "silent/clip_01.mp4")["channels"] == 0
    assert cli.main(["clip", str(silent), "--out", str(tmp_path / "x")]) == 1 and "shorter than one clip" in capsys.readouterr().err and not (tmp_path / "x").exists()
    assert cli.main(["clip", str(silent), "--out", str(tmp_path), "--keywords", "a"]) == 1 and "--words" in capsys.readouterr().err


def test_shot_changes_do_not_depend_on_the_blocks(monkeypatch):
    rng = np.random.default_rng(0)
    looks = [cv2.resize(rng.integers(0, 255, (9, 16), np.uint8), (144, 80), interpolation=cv2.INTER_CUBIC) for _ in range(5)]
    cuts = [500, 1022, 1025 + 4, 2050]
    film = [looks[sum(i >= c for c in cuts)] for i in range(2200)]
    monkeypatch.setattr(clipper, "decode", lambda *a, **k: iter(film))
    assert clipper.shot_changes("x", {"width": 160, "height": 90}) == cuts


# ---------- vertical ----------
def test_the_path_ignores_jitter_follows_slowly_and_jumps_at_a_cut():
    rng = np.random.default_rng(1)
    still = 500 + rng.uniform(-20, 20, 240)
    p = reframe.smooth(still, 24, dead=36)
    assert np.ptp(p) < 12 and np.abs(np.diff(p)).max() < 1 < np.abs(np.diff(still)).max()
    walk = np.r_[np.full(48, 300.0), np.full(120, 700.0)]
    p = reframe.smooth(walk, 24, dead=36)
    assert np.all(np.diff(p) >= 0) and np.diff(p).max() < 0.1 * 400 and abs(p[-1] - 664) < 1  # no overshoot; rests at the edge of the dead zone
    p = reframe.smooth(walk, 24, dead=36, cuts=(48,))
    assert p[47] == 300 and p[48] == 700


def scene(n, w=640, h=360, x=lambda i: 150 + 2 * i):
    """A bright ball on a still, dim texture."""
    back = (moving(1, w, h)[0] // 4).astype(np.uint8)
    return [cv2.circle(back.copy(), (round(x(i)), h // 2), 40, (240, 220, 200), -1) for i in range(n)]


def ball(film, w, h):
    return [float(np.nonzero(f > 150)[1].mean()) for f in decode(film, w, h, gray=True)]


@needs_ffmpeg
def test_reframe_is_9_16_smooth_and_keeps_the_sound(make_video, tmp_path, capsys):
    film, out = make_video(scene(96), FPS, audio="sine=frequency=440"), tmp_path / "直式.mp4"
    rng = np.random.default_rng(5)

    def shaky(gray):  # finds the ball, 12 px wrong at random
        return [(int(np.nonzero(gray > 150)[1].mean() - 40 + rng.integers(-12, 13)), 140, 80, 80)]

    r = reframe.reframe(film, out, width=540, height=960, faces=shaky)
    info = probe(out)
    assert (info["width"], info["height"], info["frames"], info["fps"], info["audio_codec"]) == (540, 960, 96, "24/1", "aac") and info["width"] * 16 == info["height"] * 9
    assert r["looks"]["face"] == 24 and r["travel"]["smoothed"] < r["travel"]["wanted"] and r["largest_step"] < 0.04
    assert all(100 < x < 440 for x in ball(out, 540, 960))  # the ball never leaves the middle of the picture

    def sound(p):
        return np.frombuffer(run([tool("ffmpeg"), "-v", "error", "-i", str(p), "-map", "0:a:0", "-ac", "1", "-f", "s16le", "-"]).stdout, "<i2")

    a, b = sound(film), sound(out)
    assert abs(len(a) - len(b)) <= 1024 and np.array_equal(a[:90000], b[:90000])  # copied, so the samples are the same


@needs_ffmpeg
def test_without_a_face_the_crop_follows_what_moves(make_video, tmp_path, capsys):
    film = make_video(scene(72, x=lambda i: 120 + 5 * i), 24)
    assert cli.main(["reframe", str(film), "--out", str(tmp_path / "v.mp4"), "--size", "270x480", "--report", str(tmp_path / "r.json")]) == 0
    r = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert r["looks"]["motion"] > 10 and r["looks"]["face"] == 0 and len(r["path"]) == 72 and r["path"][-1] - r["path"][0] > 150 and r["audio"] == ""
    assert "path" not in json.loads(capsys.readouterr().out)


@needs_ffmpeg
def test_reframe_jumps_at_a_shot_change_and_takes_tall_and_ntsc_films(make_video, tmp_path):
    other = [255 - f for f in scene(36, x=lambda i: 520)]
    r = reframe.reframe(make_video(scene(36, x=lambda i: 120) + other, 24), tmp_path / "a.mp4", width=270, height=480,
                        faces=lambda g: [(80, 140, 80, 80)] if g.mean() < 128 else [(480, 140, 80, 80)])
    assert r["shot_changes"] == [36] and r["path"][35] < 200 < 500 < r["path"][36] and r["largest_step"] < 0.001
    tall = make_video(scene(24, 180, 640, x=lambda i: 90), 24)
    assert reframe.reframe(tall, tmp_path / "b.mp4", width=270, height=480)["crop"] == [180, 320]
    ntsc = tmp_path / "ntsc.mp4"
    run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30000/1001:d=2", "-pix_fmt", "yuv420p", str(ntsc)])
    assert reframe.reframe(ntsc, tmp_path / "c.mp4", width=270, height=480)["fps"] == probe(ntsc)["fps"] == "30000/1001"


@needs_ffmpeg
def test_phone_films_with_a_changing_frame_rate_stay_in_time(make_video, tmp_path):
    film, vfr = make_video(scene(96), 24, audio="sine=frequency=440"), tmp_path / "phone.mp4"
    run([tool("ffmpeg"), "-v", "error", "-i", str(film), "-vf", "select='lt(n,48)+not(mod(n,3))'", "-fps_mode", "vfr", "-c:a", "copy", str(vfr)])
    assert not probe(vfr)["cfr"]
    r = reframe.reframe(vfr, tmp_path / "v.mp4", width=270, height=480)
    num, den = map(int, r["fps"].split("/"))
    assert abs(r["frames"] * den / num - 4) < 0.15 and probe(tmp_path / "v.mp4")["cfr"]


def test_reframe_refuses_other_shapes_and_overwriting(tmp_path):
    for args, text in (((tmp_path / "a.mp4", tmp_path / "b.mp4", 1080, 1080), "9:16"), ((tmp_path / "a.mp4", tmp_path / "a.mp4", 1080, 1920), "replace")):
        with pytest.raises(ValueError, match=text):
            reframe.reframe(*args[:2], width=args[2], height=args[3])


def portrait(w=640, h=360, x=420):
    """The public domain NASA portrait of scikit-image, on a gray wall. It is not part of this repository."""
    from skimage import data
    face = cv2.resize(data.astronaut()[..., ::-1][:300, 60:360], (h * 2 // 3, h * 2 // 3), interpolation=cv2.INTER_AREA)
    out = np.full((h, w, 3), 110, np.uint8)
    out[60:60 + len(face), x - len(face) // 2:x - len(face) // 2 + len(face)] = face
    return out


@needs_ffmpeg
def test_the_built_in_detector_finds_a_real_face_or_says_that_it_is_missing(make_video, tmp_path, capsys):
    film = make_video([portrait(x=400 + i // 4) for i in range(48)], 24)
    r = reframe.reframe(film, tmp_path / "v.mp4", width=270, height=480)
    if haar():  # OpenCV 4, which this package asks for
        assert r["face_detector"] == "found" and r["looks"]["face"] == sum(r["looks"].values()) and abs(r["path"][-1] - 411) < 40
        assert cover_picker.covers(film, tmp_path / "c", count=1, faces=True)["covers"][0]["face"] > 0.01
    else:
        assert "below version 5" in r["face_detector"] and r["looks"]["face"] == 0
        assert cli.main(["covers", str(film), "--out", str(tmp_path / "c"), "--faces"]) == 1 and "below version 5" in capsys.readouterr().err


# ---------- beats ----------
@needs_ffmpeg
@pytest.mark.parametrize("bpm, first", [(120, 0.0), (120, 0.33), (90, 0.2), (174, 0.1)])
def test_beats_of_a_drum_track(bpm, first, tmp_path):
    x, kicks = drums(bpm, 20, first)
    b = beatsync.find_beats(wav(tmp_path / "鼓.wav", x))
    off = [min(abs(t - k) for k in kicks) for t in b.beats]
    print(f"{bpm} BPM from {first} s: measured {b.bpm}, largest error {max(off) * 1000:.1f} ms, mean {np.mean(off) * 1000:.1f} ms, {len(b.beats)} of {len(kicks)}")
    assert abs(b.bpm - bpm) < 0.5 and max(off) < 0.02 and len(kicks) - 2 <= len(b.beats) <= len(kicks) and b.confidence > 0.3


@needs_ffmpeg
def test_music_without_a_beat_is_an_error(tmp_path, capsys):
    t = np.arange(22050 * 5) / 22050
    for x, text in ((0 * t, "silent"), (t[:22050], "shorter")):
        assert cli.main(["beatsync", str(wav(tmp_path / "m.wav", x)), "--out", str(tmp_path / "b.json")]) == 1 and text in capsys.readouterr().err
    assert not (tmp_path / "b.json").exists()


def shots(*frames):
    at, out = 0, []
    for i, n in enumerate(frames):
        out.append(ShotTime(id=f"s{i}", first=at, last=at + n - 1))
        at += n
    return out


def test_snapping_keeps_the_film_whole():
    beats = [i * 0.5 for i in range(20)]
    new = beatsync.snap_cuts_to_beats(shots(22, 29, 41, 28), beats)
    assert [s.first for s in new] == [0, 24, 48, 96] and new[-1].last == 119
    assert beatsync.snap_cuts_to_beats(shots(18, 30), [2.0]) == tuple(shots(18, 30))  # nothing in reach
    assert beatsync.snap_cuts_to_beats(shots(22, 29), beats, 0) == tuple(shots(22, 29))
    rng = np.random.default_rng(0)
    for _ in range(300):
        old = shots(*rng.integers(1, 40, 12))
        new = beatsync.snap_cuts_to_beats(old, sorted(rng.uniform(0, 12, 25)), 0.25)
        assert new[0].first == 0 and new[-1].last == old[-1].last and all(b.first == a.last + 1 for a, b in zip(new, new[1:]))
        assert all(s.frames >= 1 for s in new) and all(abs(a.first - b.first) <= 6 for a, b in zip(old, new)) and [s.id for s in new] == [s.id for s in old]
    with pytest.raises(ValueError, match="gaps"):
        beatsync.snap_cuts_to_beats(shots(5, 5)[1:], beats)


@needs_ffmpeg
def test_a_brief_is_moved_onto_a_120_bpm_track(tmp_path, capsys):
    data = json.loads(DEMO.read_text(encoding="utf-8"))
    for s, x in zip((*data["hooks"], *data["shots"]), (1.9, 1.9, 1.3, 1.7, 1.1)):
        s["seconds"] = x
    (tmp_path / "brief.json").write_text(json.dumps(data), encoding="utf-8")
    music = wav(tmp_path / "m.wav", drums(120, 12)[0])
    args = ["beatsync", str(music), "--out", str(tmp_path / "beats.json"), "--brief", str(tmp_path / "brief.json")]
    assert cli.main([*args, "--brief-out", str(tmp_path / "new.json")]) == 0
    r = json.loads(capsys.readouterr().out)
    old, new = (resolve_timing(Brief.model_validate_json((tmp_path / n).read_bytes()), "AB") for n in ("brief.json", "new.json"))
    assert abs(r["bpm"] - 120) < 0.5 and all(c["on_beat"] and c["to_frame"] % 12 in (0, 1, 11) for c in r["cuts"])
    assert all(new[v].total_frames == old[v].total_frames for v in "AB") and new["A"].starts == new["B"].starts == [0, *(c["to_frame"] for c in r["cuts"])]
    assert beatsync.Beats.model_validate_json((tmp_path / "beats.json").read_bytes()).bpm == r["bpm"]
    with pytest.raises(SystemExit):
        cli.main(args)


# ---------- covers ----------
@needs_ffmpeg
def test_five_covers_are_sharp_different_and_not_black(make_video, tmp_path, capsys):
    frames = []
    for k in range(6):  # six looks of 1 s, each followed by blurred frames, black and a blank wall
        look = np.roll(moving(1, 540, 960, start=6 * k)[0], (k * 111, k * 70), axis=(0, 1)) // (1 + k % 2)
        frames += [look] * 24 + [cv2.GaussianBlur(look, (0, 0), 5)] * 8 + [np.zeros_like(look)] * 4 + [np.full_like(look, 120)] * 4
    film = make_video(frames, 24)
    assert cli.main(["covers", str(film), "--out", str(tmp_path / "封面"), "--title", "LIGHT 2026"]) == 0
    r = json.loads((tmp_path / "封面/covers_report.json").read_text(encoding="utf-8"))
    assert len(r["covers"]) == 5 and r["left_out"]["black"] == r["left_out"]["blank"] == 24 and r["left_out"]["blurred"] >= 40 and r["notes"] == []
    assert all(c["frame"] % 40 < 24 for c in r["covers"]) and len({c["frame"] // 40 for c in r["covers"]}) == 5  # only sharp frames, one of each look
    assert [c["score"] for c in r["covers"]] == sorted((c["score"] for c in r["covers"]), reverse=True)
    pictures = [read_image(tmp_path / "封面" / c["file"]) for c in r["covers"]]
    assert {p.shape for p in pictures} == {(960, 540, 3)} and all(c["file"].endswith(".png") for c in r["covers"])
    print("covers:", [(c["frame"], c["laplacian"], c["score"]) for c in r["covers"]])
    assert min(np.abs(a.astype(int) - b).mean() for i, a in enumerate(pictures) for b in pictures[:i]) > 10
    with_title = read_image(tmp_path / "封面" / r["covers"][0]["titled"])
    changed = np.abs(with_title.astype(int) - pictures[0]).max(axis=2) > 20
    assert 0.005 < changed.mean() < 0.4 and not changed[:100].any()


@needs_ffmpeg
def test_a_still_film_gives_fewer_covers_and_says_so(make_video, tmp_path):
    r = cover_picker.covers(make_video(moving(1, 160, 90) * 48, 24), tmp_path)
    assert len(r["covers"]) == 1 and "only 1" in r["notes"][0]
    with pytest.raises(ValueError, match="black or blank"):
        cover_picker.covers(make_video([np.zeros((90, 160, 3), np.uint8)] * 24, 24), tmp_path)


def test_faces_box_format():
    find = haar()
    if find:
        ((x, y, w, h),) = find(cv2.cvtColor(portrait(), cv2.COLOR_BGR2GRAY))
        assert 340 < x + w / 2 < 480 and w == h
