"""Hardware H.264 encoders for the last step, assemble(), and the test each has to pass first. Engines never use one.

An encoder counts as usable only after 12 frames of colour bars at the real size of the film came back complete, as yuv420p, labelled BT.709 and in the
right colours. The size matters: NVENC refuses pictures below about 145 pixels that other encoders take, and limits differ at the top as well.
A pass is kept for seven days in hardware.json of the state folder, for this FFmpeg, encoder, size and driver. A failure is not kept.
Whatever goes wrong while an encoder is looked for or tested, a driver that hangs included, the answer is libx264 and the reason.
"""
from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from framecraft.media import Codec, Encoder, atomic_write_json, decode, probe, run, software, tool

SOFTWARE = "libx264"
FRAMES, TOLERANCE, MAX_AGE_S = 12, 8, 7 * 86400  # tolerance: of 255, for the middle of a bar
TEST_S, GRACE_S = 20, 5  # for the whole test of one encoder, then for its programs to end
BARS = np.array([(235, 235, 235), (16, 200, 200), (200, 200, 16), (16, 200, 16), (200, 16, 200), (16, 16, 200), (200, 16, 16), (16, 16, 16)], np.uint8)  # BGR


def vaapi_device() -> str:
    return os.environ.get("FRAMECRAFT_VAAPI_DEVICE") or "/dev/dri/renderD128"


def codecs(width: int, height: int) -> dict[str, Codec]:
    """In the order they are tried. Constant quality near that of libx264 at CRF 16 where the encoder has such a mode."""
    out = {"h264_nvenc": Codec("h264_nvenc", ("-preset", "p5", "-rc", "vbr", "-cq", "18", "-b:v", "0")),
           "h264_qsv": Codec("h264_qsv", ("-preset", "slow", "-global_quality", "18"), upload="format=nv12"),
           "h264_amf": Codec("h264_amf", ("-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "18"), upload="format=nv12")}
    if sys.platform == "darwin":
        out = {"h264_videotoolbox": Codec("h264_videotoolbox", ("-b:v", str(round(width * height * 6))))}
    if sys.platform == "linux":
        device = ("-init_hw_device", f"vaapi=va:{vaapi_device()}", "-filter_hw_device", "va")
        out["h264_vaapi"] = Codec("h264_vaapi", ("-rc_mode", "CQP", "-qp", "18"), device, "format=nv12,hwupload")
    return out


def listed(width: int, height: int) -> dict[str, Codec]:
    """The encoders this FFmpeg was built with. Whether the machine has the chip is another question."""
    have = run([tool("ffmpeg"), "-hide_banner", "-encoders"], timeout=30).stdout.decode("utf-8", "replace")
    return {k: c for k, c in codecs(width, height).items() if re.search(rf"\b{k}\b", have) and (k != "h264_vaapi" or os.path.exists(vaapi_device()))}


def driver() -> str:
    """Versions of the display drivers, read without starting a program."""
    if sys.platform == "win32":
        import winreg
        found, root = set(), r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        for i in range(32):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, rf"{root}\{i:04d}") as k:
                    found.add(f"{winreg.QueryValueEx(k, 'DriverDesc')[0]} {winreg.QueryValueEx(k, 'DriverVersion')[0]}")
            except OSError:
                continue
        return "; ".join(sorted(found))
    nvidia = Path("/proc/driver/nvidia/version")
    return "; ".join([platform.platform(), *([nvidia.read_text(encoding="utf-8").splitlines()[0]] if nvidia.is_file() else []), vaapi_device()])


def key(name: str, width: int, height: int) -> str:
    ffmpeg = tool("ffmpeg")
    version = run([ffmpeg, "-version"], timeout=30).stdout.decode("utf-8", "replace").splitlines()[0]
    return json.dumps([ffmpeg, version, name, width, height, driver()], ensure_ascii=False)


def _store() -> Path:
    from framecraft.publish.receipts import state_dir
    return state_dir() / "hardware.json"


def _passed() -> dict[str, float]:
    try:
        return {k: float(t) for k, t in json.loads(_store().read_text(encoding="utf-8")).items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


# shortcut: two runs that write at the same moment can lose one entry, which costs one more test; lock the file if tests become slow
def _keep(rows: dict[str, float]) -> None:
    try:
        _store().parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(_store(), rows)
    except OSError:
        pass  # no cache, only slower


def forget(name: str) -> None:
    """After a failure in real use: test this encoder again next time, at every size."""
    _keep({k: t for k, t in _passed().items() if _encoder(k) not in (name, None)})


def _encoder(k: str) -> str | None:
    """The encoder in a key(). None: this is no such key, so the row is of no use."""
    try:
        return json.loads(k)[2]
    except (ValueError, TypeError, LookupError):
        return None


def bars(i: int, width: int, height: int) -> np.ndarray:
    """Frame i: every bar moves on by one place, so a lost, repeated or swapped frame shows in the colours."""
    return np.broadcast_to(BARS[(np.arange(width) * len(BARS) // width + i) % len(BARS)], (height, width, 3))


def _why(e: Exception) -> str:
    return " ".join(str(e).split())[-300:] or type(e).__name__


def test(codec: Codec, width: int, height: int) -> str:
    """Encode the bars and look at the result. Returns what is wrong, or nothing, after TEST_S and GRACE_S at the latest."""
    said: list[str] = []
    end = time.monotonic() + TEST_S
    # in a thread, because a program that is stuck inside its driver may not even react to being ended
    t = threading.Thread(target=lambda: said.append(_test(codec, width, height, lambda: max(0.1, end - time.monotonic()))), name="encoder test", daemon=True)
    t.start()
    t.join(TEST_S + GRACE_S)
    return said[0] if said else f"gave no result within {TEST_S} s"


def _test(codec: Codec, width: int, height: int, left: Callable[[], float]) -> str:
    try:
        with tempfile.TemporaryDirectory(prefix="framecraft-probe-", ignore_cleanup_errors=True) as d:
            film = Path(d) / "bars.mp4"
            with Encoder(film, width, height, 24, codec=codec, timeout=left()) as enc:
                for i in range(FRAMES):
                    enc.write(bars(i, width, height).tobytes())
            got = probe(film, left())
            if (got["width"], got["height"], got["frames"], got["codec"], got["pix_fmt"]) != (width, height, FRAMES, "h264", "yuv420p"):
                return f"gives {got['frames']} frames of {got['width']}x{got['height']} {got['codec']} {got['pix_fmt']}"
            log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(film)], timeout=left(), check=False)
            if not re.search(rb"Video: h264.*?yuv420p\(tv, bt709[,)]", log.stderr):
                return "does not label the film as BT.709"
            at = [(2 * b + 1) * width // (2 * len(BARS)) for b in range(len(BARS))]
            off = max(int(np.abs(np.median(f[height // 2 - 2:height // 2 + 2, [x + d for x in at for d in (-1, 0, 1)]].reshape(4, len(at), 3, 3), axis=(0, 2))
                                 - bars(i, width, height)[0, at]).max()) for i, f in enumerate(decode(film, width, height, timeout=left())))
            return f"changes colours by {off} of 255" if off > TOLERANCE else ""
    except Exception as e:  # only the bars are read here, so nothing that goes wrong is about the film
        # only our own time limit has this cause; whatever the encoder said before it was ended is the better answer
        return f"gave no result within {TEST_S} s" if isinstance(e.__cause__, subprocess.TimeoutExpired) else _why(e)


test.__test__ = False  # not for pytest


def check(codec: Codec, width: int, height: int) -> str:
    """test(), unless this very encoder passed it within the last seven days."""
    try:
        k = key(codec.name, width, height)
    except Exception as e:  # neither the version of FFmpeg nor that of the driver is worth a film
        return f"FFmpeg or the driver could not be identified: {_why(e)}"
    rows, now = _passed(), time.time()
    if 0 <= now - rows.get(k, 0) < MAX_AGE_S:
        return ""
    if not (bad := test(codec, width, height)):
        _keep({**{x: t for x, t in rows.items() if 0 <= now - t < MAX_AGE_S}, k: now})
    return bad


def choose(encoder: str, width: int, height: int) -> tuple[Codec, str]:
    """The codec, and why it is no hardware encoder although one was asked for."""
    if encoder == SOFTWARE:
        return software(), ""
    if encoder != "auto":
        raise ValueError(f"unknown encoder {encoder}; choose {SOFTWARE} or auto")
    try:
        found = listed(width, height)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        return software(), f"the encoders of this FFmpeg could not be listed: {_why(e)}"
    tried = []
    for name, codec in found.items():
        if not (bad := check(codec, width, height)):
            return codec, ""
        tried.append(f"{name}: {bad}")
    return software(), "; ".join(tried) or "this FFmpeg has no hardware encoder that fits this system"
