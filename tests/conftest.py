import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from reelforge import hardware, memory  # noqa: E402
from reelforge.backends import registry as backend_registry  # noqa: E402
from reelforge.media import Encoder, find_tool, run, tool, write_image  # noqa: E402

needs_ffmpeg = pytest.mark.skipif(not find_tool("ffmpeg"), reason="ffmpeg not installed")


def moving(n, w, h, start=0):
    """Textured picture that scrolls 4 px per frame."""
    rng = np.random.default_rng(7)
    big = np.kron(rng.integers(40, 200, (h // 8 + 1, w // 8 + 80, 3), np.uint8), np.ones((8, 8, 1), np.uint8))
    return [big[:h, 4 * i:4 * i + w].copy() for i in range(start, start + n)]


@pytest.fixture(scope="session")
def make_video(tmp_path_factory):
    """make_video(frames, fps, audio=lavfi expression) -> path under a CJK folder name."""
    folder = tmp_path_factory.mktemp("影片")
    count = iter(range(10**6))

    def make(frames, fps=24, audio=None):
        n, (h, w) = next(count), frames[0].shape[:2]
        wav = None
        if audio:
            wav = folder / f"聲音{n}.wav"
            run([tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", audio, "-t", str(len(frames) / fps), "-ar", "48000", "-c:a", "pcm_s16le", str(wav)])
        out = folder / f"片段{n}.mp4"
        with Encoder(out, w, h, fps, audio=wav, frames=len(frames)) as e:
            for f in frames:
                e.write(f.tobytes())
        return out

    return make


@pytest.fixture(autouse=True)
def own_state(tmp_path, monkeypatch):
    """Receipts of a test never reach the home folder of the person who runs it, and its keys never reach a test."""
    for e in ("PEXELS_API_KEY", "PIXABAY_API_KEY", "REELFORGE_LLM_BASE_URL", "REELFORGE_LLM_MODEL", "REELFORGE_LLM_API_KEY", "REELFORGE_COMFY_URL",
              "REELFORGE_COMFY_TOKEN", "REELFORGE_COMFY_LOCAL_URL", "POSTIZ_API_URL", "POSTIZ_API_KEY", "FAL_KEY",
              "REELFORGE_DISABLE_LOCAL_GPU", "FRAMECRAFT_DISABLE_LOCAL_GPU"):
        monkeypatch.delenv(e, raising=False)
    monkeypatch.setattr(backend_registry, "_DISABLE_LOCAL_GPU", False)
    monkeypatch.setattr(memory, "_low", False)  # the machine that runs the tests does not change what they test
    for m in ("reelforge.sources.stock", "reelforge.backends.fal_video"):
        monkeypatch.setattr(f"{m}._open", lambda *a, **k: pytest.fail("a test reached for the network"))
    monkeypatch.setattr(hardware, "codecs", lambda width, height: {})  # no test depends on the graphics card, or uses it
    monkeypatch.setenv("REELFORGE_STATE_DIR", str(tmp_path / "state"))


@pytest.fixture
def frame_files(tmp_path):
    out = []
    for name, v in (("首幀.png", 60), ("尾幀.png", 180)):
        write_image(tmp_path / name, np.full((64, 36, 3), v, np.uint8))
        out.append(tmp_path / name)
    return out
