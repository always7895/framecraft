"""A voice without any setting: BreezyVoice, on the processor, in a Python environment of its own.

  framecraft voice install [--yes]                          shows source, size and licences, and downloads after you agree
  framecraft voice say "TEXT" --out x.wav [--voice NAME] [--speed 1.0]
  framecraft voice list
  framecraft voice remove                                   deletes everything the installation wrote

Everything lies in the folder voice/ of FRAMECRAFT_STATE_DIR (~/.framecraft). A segment of a brief that names no provider and no voice uses it.
It speaks Mandarin, also with English words in it, and English. The voices were designed by a computer and are no recordings of a person;
FrameCraft offers no voice cloning. How the default was chosen, with numbers: docs/VOICE.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from framecraft import __version__
from framecraft.backends.base import BackendError
from framecraft.media import atomic_write_json, sha256_file, sha256_json

REVISION = "ad76c6f99b9fe151545c37305082aa8aa1e40dea"
SOURCE = f"https://huggingface.co/gnehs/BreezyVoice-ONNX/resolve/{REVISION}/"
FILES = {  # name: (bytes, SHA-256)
    "text_encoder.onnx": (62117414, "bd80ef2a03df578642652030218193eb77a5fc020675a29e25cb499cb85dab69"),
    "llm_step.onnx": (147773898, "e961ff966e8c1e9ef59e283fac9ed0814d18cca99a475564e30a106d1e9e9fc7"),
    "flow_encoder.onnx": (56417148, "3dfe7b51272e257a6c2bd88c9c6320f0163e8713197d9a636e10bbe7bc2acb53"),
    "flow_estimator.onnx": (165054327, "b877b8e69376b6fc1b1522c839bb1482d184a14c0db54a586d6fdd7d6fa6bc4b"),
    "hift.onnx": (81911717, "590b16b02c91ac4b1d598af136fb2c542ce313acbca2d2fb92524f118107ce42"),
    "speech_embedding.f16": (8388608, "144a0e103f9bed3c516777bd9e440342b31f20e74c22a054a6cea4038e72a348"),
    "sos_task.f32": (8192, "22026cb2eea2c4ae1124f525f1155f297fdb5b077190b3c1cec408c232071780"),
    "tokenizer/multilingual.tiktoken": (816730, "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"),
    "voices/female_zh.json": (27628, "1b0b12ab0f12cb294dc9fae2506a5d8b10edd820aa08ce319f7592de36cf1045"),
    "voices/female_zh.feat.f16": (57280, "2e451225a82ea49eb909e1edd078c8db1d0dc1b8327c442ee7aee923ee7663cc"),
    "voices/male_zh.json": (27768, "d5711e147b5a7b42818afb60cfdc25f0cbbfbb42c1512db9b62d99393fec90c3"),
    "voices/male_zh.feat.f16": (63520, "404d644493fd5a19046b6c74568befb395bf7591191cd599c2dc51a44871d813"),
}
VOICES = {"female_tw": "woman, Taiwan accent by measurement", "female_zh": "woman, accent below our limit", "male_zh": "man, accent below our limit"}
OWN_VOICE = Path(__file__).with_name("voices") / "female_tw.npz"  # part of this package
LICENCES = (("BreezyVoice by MediaTek Research, ONNX files by gnehs", "Apache-2.0", "https://huggingface.co/gnehs/BreezyVoice-ONNX"),
            ("onnxruntime", "MIT", "https://pypi.org/project/onnxruntime"), ("numpy", "BSD-3-Clause", "https://pypi.org/project/numpy"),
            ("protobuf", "BSD-3-Clause", "https://pypi.org/project/protobuf"), ("flatbuffers", "Apache-2.0", "https://pypi.org/project/flatbuffers"),
            ("packaging", "Apache-2.0 or BSD-2-Clause", "https://pypi.org/project/packaging"))
REQUIREMENTS = Path(__file__).with_name("voice_requirements.txt")


def root() -> Path:
    from framecraft.publish.receipts import state_dir
    return state_dir().resolve() / "voice"


def python() -> Path:
    return root() / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def version() -> str:
    """Changes with any file of the model and any package."""
    return sha256_json({"files": FILES, "packages": sha256_file(REQUIREMENTS)})


def installed() -> bool:
    """A finished installation of exactly this version. The mark is written last."""
    try:
        return json.loads((root() / "installed.json").read_text(encoding="utf-8"))["version"] == version() and python().is_file()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def fetch(name: str) -> None:
    """One file of the model. A download that broke off goes on where it stopped; a file with another content is deleted."""
    size, digest = FILES[name]
    out = root() / "model" / name
    if out.is_file() and out.stat().st_size == size and sha256_file(out) == digest:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    have = part.stat().st_size if part.is_file() else 0
    if have > size:
        have = 0
    if have < size:
        headers = {"User-Agent": f"framecraft-studio/{__version__}"} | ({"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(urllib.request.Request(SOURCE + name, headers=headers), timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                while block := r.read(1 << 20):
                    f.write(block)
                    if f.tell() > size:
                        break
        except OSError as e:
            raise BackendError(f"{name}: the download broke off ({type(e).__name__}); run framecraft voice install again to go on") from e
        if part.stat().st_size < size:
            raise BackendError(f"{name}: the download broke off; run framecraft voice install again to go on")
    if sha256_file(part) != digest:
        part.unlink()
        raise BackendError(f"{name}: SHA-256 does not match the pinned one; the file was deleted and nothing was installed")
    part.replace(out)


def environment() -> None:
    """A virtual environment with pinned packages. pip checks their hashes and builds nothing."""
    def go(*cmd: str) -> None:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
        if p.returncode:
            raise BackendError(f"the Python environment of the voice was not made: {(p.stderr or p.stdout).decode('utf-8', 'replace').strip()[-400:]}")
    if not python().is_file():
        go(sys.executable, "-m", "venv", "--clear", str(root() / "venv"))
    go(str(python()), "-I", "-m", "pip", "install", "--disable-pip-version-check", "--require-hashes", "--only-binary", ":all:", "-r", str(REQUIREMENTS))


def install() -> None:
    from . import tts
    (root() / "installed.json").unlink(missing_ok=True)
    root().mkdir(parents=True, exist_ok=True)
    tts.close_engine()
    environment()
    for i, name in enumerate(FILES, 1):
        print(f"{i}/{len(FILES)} {name}", file=sys.stderr, flush=True)
        fetch(name)
    atomic_write_json(root() / "installed.json", {"version": version(), "source": SOURCE, "license_id": "Apache-2.0"})
    try:  # it has to speak here, not only to be complete
        tts.BreezyVoiceTTSProvider().speak("安裝完成。", root() / "test.wav")
    except BaseException:
        (root() / "installed.json").unlink(missing_ok=True)
        raise
    finally:
        (root() / "test.wav").unlink(missing_ok=True)


def remove() -> None:
    from .tts import close_engine
    close_engine()
    if root().exists():
        shutil.rmtree(root())


def plan() -> str:
    rows = [f"  {what}: {licence}, {url}" for what, licence, url in LICENCES]
    return "\n".join([f"This downloads {sum(s for s, _ in FILES.values()) / 1e6:.0f} MB from huggingface.co and about 50 MB of packages from pypi.org to {root()}:", *rows])


def main(argv=None) -> int:
    from . import tts
    ap = argparse.ArgumentParser(prog="framecraft voice", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("install").add_argument("--yes", action="store_true", help="agree to the download without being asked")
    sub.add_parser("list")
    sub.add_parser("remove")
    p = sub.add_parser("say")
    p.add_argument("text")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--voice", default="", choices=("", *VOICES))
    p.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "install":
            if installed():
                print("already installed")
                return 0
            print(plan())
            if not a.yes and (not sys.stdin.isatty() or input("Download? [y/N] ").strip().lower() not in ("y", "yes")):
                print("nothing was downloaded; agree with --yes", file=sys.stderr)
                return 1
            install()
            print(f"installed; {tts.DEFAULT_VOICE} speaks whenever a brief names no voice")
        elif a.cmd == "remove":
            remove()
            print("removed")
        elif a.cmd == "list":
            print(json.dumps({"installed": installed(), "default": tts.DEFAULT_VOICE, "voices": VOICES}, ensure_ascii=False, indent=1))
        else:
            if not 0.5 <= a.speed <= 2:
                raise ValueError("--speed lies between 0.5 and 2")
            print(tts.BreezyVoiceTTSProvider().speak(a.text, a.out, a.voice, a.speed).name)
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        tts.close_engine()
    return 0


if __name__ == "__main__":
    sys.exit(main())
