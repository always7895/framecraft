"""Does a change of the code change the film? Renders the demo film with an older commit and with the files as they are now, and compares every frame.

  python tools/render_regression.py --base REF

Exit code 0: picture, sound and times are identical. 1: they differ; the first frame and the first piece of sound that differ are printed, and what the
reference check of framecraft vqa says about it. 2: one of the two could not be rendered or read, so nothing was compared.

A difference is not a mistake by itself: a commit that is meant to change the picture ends with 1, and a person decides. Both films are made on this
machine with libx264, because another machine or another FFmpeg may give other frames. For that reason no hash is ever stored. It covers what the demo
film uses, the procedural engine, cards, score, master and assembly, and not Three.js, Manim, Blender, voices or hardware encoders.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from framecraft.media import run, tool  # noqa: E402
from framecraft.qa.vqa_gate import Thresholds, compare  # noqa: E402


def export(ref: str, out: Path) -> Path:
    data = run(["git", "-C", str(ROOT), "archive", "--format=tar", "--end-of-options", ref, "framecraft"]).stdout
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(out, filter="data")
    return out


def render(tree: Path, out: Path) -> Path:
    """A draft is assembled like the film but skips the gates, so a change that a gate would refuse is still compared."""
    env = {**os.environ, "PYTHONPATH": str(tree), "FRAMECRAFT_STATE_DIR": str(out / "state"), "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, "-m", "framecraft", "autopilot", "--demo", "--draft", "--encoder", "libx264", "--out", str(out)], cwd=tree, env=env,
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=900)
    film = out / "draft_A.mp4"
    if p.returncode or not film.is_file():
        raise RuntimeError(f"exit code {p.returncode}: {(p.stderr or p.stdout).decode('utf-8', 'replace')[-1500:]}")
    return film


def hashes(film) -> tuple[list[str], list[str]]:
    """One line per decoded frame and per decoded piece of sound, each with its time. Without the two options FFmpeg evens out the times first."""
    text = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(film), "-map", "0:v:0", "-map", "0:a:0?", "-fps_mode:v", "passthrough", "-enc_time_base:v", "demux",
                "-f", "framehash", "-"]).stdout.decode()
    head = [x for x in text.splitlines() if x.startswith("#") and not x.startswith("#software")]
    rows = [x for x in text.splitlines() if x and not x.startswith("#")]
    if not rows:
        raise RuntimeError(f"no frame in {Path(film).name}")
    picture, sound = ([x for x in rows if x.startswith(f"{n},")] for n in (0, 1))
    return [*picture, *(x for x in head if " 1:" not in x)], [*sound, *(x for x in head if " 1:" in x)]


def differences(old, new) -> list[str]:
    out = []
    for what, one, a, b in zip(("picture", "sound"), ("frame", "piece"), hashes(old), hashes(new)):
        if a != b:
            bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
            size = [sum(not x.startswith("#") for x in y) for y in (a, b)]
            out.append(f"{what}: {len(bad)} of {size[0]} differ, the first is {one} {bad[0]}" if size[0] == size[1] else
                       f"{what}: {size[1]} instead of {size[0]}, the first that differs is {one} {bad[0] if bad else min(size)}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, metavar="REF", help="commit, tag or branch to compare with")
    a = ap.parse_args(argv)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        films = []
        for name, tree in (("the files as they are now", lambda: ROOT), (a.base, lambda: export(a.base, Path(t) / "base"))):
            try:
                films.append(render(tree(), Path(t) / f"film{len(films)}"))
            except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
                print(f"error: no film from {name}: {e}", file=sys.stderr)
                return 2
        new, old = films
        try:
            found = differences(old, new)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
            print(f"error: the films could not be compared: {e}", file=sys.stderr)
            return 2
        if not found:
            print(f"identical to {a.base}: picture, sound and times")
            return 0
        print(f"different from {a.base}", *found, sep="\n")
        try:
            print(*(compare(old, new, Thresholds())["fails"] or ["within the limits of framecraft vqa --ref"]), sep="\n")
        except ValueError as e:  # another size or length
            print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
