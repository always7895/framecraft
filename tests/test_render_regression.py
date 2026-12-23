import shutil

import pytest
import render_regression
from conftest import ROOT, moving, needs_ffmpeg
from render_regression import differences, main

from framecraft.media import run, tool

pytestmark = needs_ffmpeg
MUSIC = "aevalsrc=0.2*sin(2*PI*(200+90*t)*t):s=48000"


@pytest.fixture(scope="module", autouse=True)
def supported(tmp_path_factory):
    out = tmp_path_factory.mktemp("options") / "x.mp4"
    try:
        run([tool("ffmpeg"), "-v", "error", "-f", "lavfi", "-i", "color=s=16x16:d=0.2", "-fps_mode:v", "passthrough", str(out)])
        run([tool("ffmpeg"), "-v", "error", "-i", str(out), "-fps_mode:v", "passthrough", "-enc_time_base:v", "demux", "-f", "framehash", "-"])
    except RuntimeError as e:
        pytest.skip(f"this FFmpeg lacks an option the comparison needs: {e}")


# ---------- two files ----------
@pytest.fixture(scope="module")
def film(make_video):
    return make_video(moving(24, 180, 320), audio=MUSIC)


def altered(film, tmp_path, *options):
    out = tmp_path / "altered.mp4"
    run([tool("ffmpeg"), "-v", "error", "-y", "-i", str(film), *options, str(out)])
    return out


def test_another_title_is_no_difference(film, tmp_path):
    assert differences(film, film) == differences(film, altered(film, tmp_path, "-c", "copy", "-metadata", "title=x")) == []


@pytest.mark.parametrize("options, what", [
    (("-vf", "eq=brightness=0.02", "-c:v", "libx264", "-qp", "0", "-c:a", "copy"), "picture"),
    (("-vf", "eq=brightness=0.012:enable='mod(n,2)'", "-c:v", "libx264", "-qp", "0", "-c:a", "copy"), "picture"),
    (("-c:v", "copy", "-af", "volume=0.98", "-c:a", "aac"), "sound"),
    (("-c:v", "copy", "-af", "adelay=42", "-c:a", "aac", "-t", "1"), "sound"),
    (("-c:v", "copy", "-an"), "sound"),
    (("-c", "copy", "-t", "0.5"), "picture")])
def test_degraded_films_differ(film, tmp_path, options, what):
    assert any(x.startswith(what) for x in differences(film, altered(film, tmp_path, *options)))


def test_one_frame_shown_at_another_time_differs(film, tmp_path):
    def lossless(name, shift):
        out = tmp_path / name
        run([tool("ffmpeg"), "-v", "error", "-i", str(film), "-vf", f"settb=1/24000,setpts=N*1000+{shift}*eq(N\\,5)", "-fps_mode:v", "passthrough", "-enc_time_base:v", "1/24000",
             "-c:v", "libx264", "-qp", "0", "-bf", "0", "-video_track_timescale", "24000", "-c:a", "copy", str(out)])
        return out

    even, odd = lossless("even.mp4", 0), lossless("odd.mp4", 300)
    found = differences(even, odd)
    assert len(found) == 1 and found[0].startswith("picture: ") and found[0].endswith(("frame 4", "frame 5"))  # 4, where its length is part of the line


# ---------- two versions of the code ----------
@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    """The package as it is now, committed to a repository of its own."""
    root = tmp_path_factory.mktemp("程式 tree")
    shutil.copytree(ROOT / "framecraft", root / "framecraft", ignore=shutil.ignore_patterns("__pycache__"))
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false", "commit", "-q", "-m", "x"]):
        run(["git", "-C", str(root), "-c", "core.autocrlf=false", *args])
    return root


@pytest.mark.parametrize("file, old, new, code, said, unsaid", [
    (None, "", "", 0, "identical", "differ"),
    ("backends/procedural.py", "soft += 0.55 *", "soft += 0.56 *", 1, "picture:", "sound:"),
    ("post/audio_master.py", "pad *= 0.10 *", "pad *= 0.101 *", 1, "sound:", "picture:"),
    ("post/audio_master.py", "pad *= 0.10 *", "pad *= oops *", 2, "no film from the files as they are now", "differ")])
def test_old_code_against_new_code(tree, monkeypatch, capsys, file, old, new, code, said, unsaid):
    monkeypatch.setattr(render_regression, "ROOT", tree)
    if file:
        path = tree / "framecraft" / file
        before = path.read_bytes()
        assert before.count(old.encode()) == 1
        path.write_bytes(before.replace(old.encode(), new.encode()))
    try:
        assert main(["--base", "HEAD"]) == code, capsys.readouterr()
    finally:
        if file:
            path.write_bytes(before)
    out = "".join(capsys.readouterr())
    assert said in out and unsaid not in out.replace("brightness", "")


def test_an_unknown_base_is_not_called_identical(tree, monkeypatch, capsys, film):
    monkeypatch.setattr(render_regression, "ROOT", tree)
    monkeypatch.setattr(render_regression, "render", lambda *a: film)
    assert main(["--base", "no-such-commit"]) == 2 and "no film from no-such-commit" in capsys.readouterr().err
