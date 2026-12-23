"""Shared media helpers: FFmpeg processes, Unicode-safe image I/O, hashing and WCAG contrast."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterator
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

EXACT = "accurate_rnd+full_chroma_int"  # swscale's fast path darkens every generation by about 2/255


class AudioDurationMismatchError(ValueError):
    """The sound is longer or shorter than the picture. Cutting it silently would drop narration."""


def find_tool(name: str) -> str | None:
    """Locate ffmpeg/ffprobe: FRAMECRAFT_FFMPEG / FRAMECRAFT_FFPROBE first, then PATH, then the ffmpeg of the "ffmpeg" extra."""
    path = os.environ.get(f"FRAMECRAFT_{name.upper()}") or shutil.which(name)
    if not path and name == "ffmpeg":
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return None
    return path


def tool(name: str) -> str:
    if path := find_tool(name):
        return path
    hint = ', or pip install "framecraft-studio[ffmpeg]"' if name == "ffmpeg" else ""
    raise FileNotFoundError(f"{name} not found; install it or set FRAMECRAFT_{name.upper()}{hint}")


def run(cmd: list[str], timeout: float = 900) -> subprocess.CompletedProcess:
    """No shell and byte output, so CJK paths do not depend on the console code page."""
    p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {p.stderr.decode('utf-8', 'replace')[-600:]}")
    return p


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def read_image(path) -> np.ndarray:
    """BGR uint8. cv2.imread fails on CJK paths on Windows, so decode from bytes."""
    data = np.fromfile(str(path), np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if im is None:
        raise ValueError(f"cannot decode image {path}")
    return im


def write_image(path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix, bgr)
    if not ok:
        raise ValueError(f"cannot encode image {path}")
    buf.tofile(str(path))


def probe(video) -> dict:
    """Stream facts. Frame count comes from decoding, never from container metadata. Works with ffmpeg alone when there is no ffprobe."""
    if not (ffprobe := find_tool("ffprobe")):
        return _probe_with_ffmpeg(video)
    out = run([ffprobe, "-v", "error", "-count_frames", "-show_entries",
               "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,channels,sample_rate", "-of", "json", str(video)]).stdout
    streams = json.loads(out)["streams"]
    v = next((s for s in streams if s["codec_type"] == "video"), None)
    if not v:
        raise ValueError(f"no video stream in {video}")
    a = next((s for s in streams if s["codec_type"] == "audio"), None)
    return {"width": v["width"], "height": v["height"], "fps": v["avg_frame_rate"], "cfr": v["avg_frame_rate"] == v["r_frame_rate"],
            "frames": int(v["nb_read_frames"]), "channels": a["channels"] if a else 0,
            "codec": v["codec_name"], "pix_fmt": v.get("pix_fmt", ""), "audio_codec": a["codec_name"] if a else "", "sample_rate": int(a["sample_rate"]) if a else 0}


def _probe_with_ffmpeg(video) -> dict:
    """probe() from the log of a full decode. The log rounds frame rates to two decimals, so the NTSC rates are restored by name."""
    log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:v:0?", "-map", "0:a:0?", "-fps_mode:v", "passthrough",
               "-f", "null", "-"]).stderr.decode("utf-8", "replace")
    head = log.split("Output #0")[0]

    def stream(kind: str) -> list[str]:
        m = re.search(rf"^\s*Stream #\d+:\d+.*?: {kind}: (.+)$", head, re.M)
        return [x.strip() for x in re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", m[1]).split(",")] if m else []

    def rate(unit: str) -> str:
        value = next((x.split()[0] for x in v if re.fullmatch(rf"[\d.]+k? {unit}", x)), "0")
        f = {"23.98": Fraction(24000, 1001), "29.97": Fraction(30000, 1001), "59.94": Fraction(60000, 1001)}.get(value) or \
            Fraction(value.removesuffix("k")) * (1000 if value.endswith("k") else 1)
        return f"{f.numerator}/{f.denominator}"

    v, a = stream("Video"), stream("Audio")
    size = next((m for x in v if (m := re.match(r"(\d+)x(\d+)\b", x))), None)
    count = re.findall(r"frame=\s*(\d+)", log)
    if not v or not size or not count:
        raise ValueError(f"no video stream in {video}")
    layout = a[2] if len(a) > 2 else ""
    channels = {"mono": 1, "stereo": 2, "quad": 4}.get(layout) or (int(m[1]) if (m := re.match(r"(\d+) channels", layout)) else sum(map(int, re.findall(r"\d+", layout))))
    return {"width": int(size[1]), "height": int(size[2]), "fps": rate("fps"), "cfr": rate("fps") == rate("tbr"), "frames": int(count[-1]), "channels": channels,
            "codec": v[0].split()[0], "pix_fmt": v[1], "audio_codec": a[0].split()[0] if a else "", "sample_rate": int(a[1].split()[0]) if a else 0}


def audio_seconds(path) -> float:
    """Length of the first audio stream, measured by decoding it."""
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]).stdout
    return len(raw) / 2 / 8000


def conform(source, out, width: int, height: int, fps: int, frames: int, in_s: float = 0) -> None:
    """Make a clip from elsewhere fit the film: constant frame rate, size, H.264 yuv420p, exactly `frames` frames from in_s on, no sound.

    Going up in frame rate blends neighbours, because repeated frames would be a defect of their own."""
    num, den = map(int, probe(source)["fps"].split("/"))
    change = f"framerate=fps={fps}" if den and num / den < fps else f"fps={fps}"
    # the last picture is held for one frame at most, the rounding of the rate change
    look = (f"trim=start={in_s:.6f},setpts=PTS-STARTPTS,{change},tpad=stop=1:stop_mode=clone,scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+{EXACT},"
            f"crop={width}:{height},setsar=1,format=yuv420p")
    run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(source), "-map", "0:v:0", "-vf", look, "-frames:v", str(frames), "-an", "-map_metadata", "-1",
         "-c:v", "libx264", "-crf", "12", "-preset", "fast", "-r", str(fps), str(out)])
    if (got := probe(out)["frames"]) != frames:
        Path(out).unlink()
        raise ValueError(f"{Path(source).name} gives {got} frames at {fps} fps from {in_s:g} s on, the shot needs {frames}")


def decode(video, width: int, height: int, *, gray: bool = False, start: int = 0, count: int | None = None,
           fit: str = "stretch") -> Iterator[np.ndarray]:
    """Yield decoded frames as uint8 arrays (BGR or gray). fit="cover" center-crops instead of distorting."""
    vf = [f"trim=start_frame={start}" + (f":end_frame={start + count}" if count is not None else "")]
    vf.append(f"scale={width}:{height}:flags=area+{EXACT}" if fit == "stretch"
              else f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+{EXACT},crop={width}:{height}")
    p = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf", ",".join(vf), "-fps_mode",
                          "passthrough", "-f", "rawvideo", "-pix_fmt", "gray" if gray else "bgr24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    shape = (height, width) if gray else (height, width, 3)
    size = int(np.prod(shape))
    done = False
    try:
        while buf := p.stdout.read(size):
            if len(buf) != size:
                raise RuntimeError(f"truncated frame while decoding {video}")
            yield np.frombuffer(buf, np.uint8).reshape(shape)
        done = True
    finally:
        p.stdout.close()
        if not done:
            p.kill()
        code = p.wait()
    if code:
        raise RuntimeError(f"ffmpeg could not decode {video} (exit {code})")


class Encoder:
    """Pipe frames into an H.264 MP4. Use as a context manager; write() takes raw or image bytes.

    audio must be as long as `frames`, within 0.1 s. loop_audio=True is for plain background music: it repeats and is cut at the end."""
    AUDIO_TOLERANCE_S = 0.1

    def __init__(self, out, width: int, height: int, fps: int | Fraction, *, images: bool = False, audio=None, frames: int | None = None, loop_audio: bool = False):
        self.out = Path(out)
        if audio:
            if frames is None:
                raise ValueError("audio needs the number of frames")
            if not loop_audio and abs((sound := audio_seconds(audio)) - frames / fps) > self.AUDIO_TOLERANCE_S:
                raise AudioDurationMismatchError(f"the sound lasts {sound:.2f} s, the picture {float(frames / fps):.2f} s; fix the length, or set audio_loop for background music")
        src = ["-f", "image2pipe", "-framerate", str(fps)] if images else \
            ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-framerate", str(fps)]
        cmd = [tool("ffmpeg"), "-v", "error", "-y", *src, "-i", "-"]
        if audio:  # what is left inside the tolerance is padded or cut, never the picture
            cmd += [*(["-stream_loop", "-1"] if loop_audio else []), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-af", "apad",
                    "-c:a", "aac", "-b:a", "192k", "-t", f"{float(frames / fps):.6f}"]
        cmd += ["-c:v", "libx264", "-crf", "16", "-preset", "medium", "-vf", f"scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+{EXACT},format=yuv420p",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)]
        self._log = open(self.out.with_name(self.out.name + ".log"), "w+b")
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)

    def write(self, data) -> None:
        try:
            self._p.stdin.write(data)
        except OSError:
            pass  # ffmpeg died; close() reports its real error

    def __enter__(self):
        return self

    def __exit__(self, exc, *_):
        try:
            self._p.stdin.close()
        except OSError:
            pass
        code = self._p.wait()
        self._log.seek(0)
        err = self._log.read().decode("utf-8", "replace")[-600:]
        self._log.close()
        Path(self._log.name).unlink()
        if exc or code:
            self.out.unlink(missing_ok=True)  # never leave a half-written video that looks finished
        if code and not exc:
            raise RuntimeError(f"ffmpeg encode failed: {err}")


def _linear(c) -> np.ndarray:
    c = np.asarray(c, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
_TABLE = _linear(np.arange(256))[:, None] * _WEIGHTS


def luminance(rgb) -> np.ndarray:
    """WCAG 2.x relative luminance of sRGB values in 0..255, last axis is RGB. Images (uint8) use a table with the same values."""
    rgb = np.asarray(rgb)
    if rgb.dtype == np.uint8:
        return _TABLE[rgb[..., 0], 0] + _TABLE[rgb[..., 1], 1] + _TABLE[rgb[..., 2], 2]
    return _linear(rgb) @ _WEIGHTS


def contrast(l1, l2):
    return (np.maximum(l1, l2) + 0.05) / (np.minimum(l1, l2) + 0.05)
