"""Files that only run elsewhere: the container, the Colab notebook and the pictures of the README."""
import ast
import json
import re

import pytest
from conftest import ROOT
from PIL import Image

GIFS = ("demo_3d_card", "demo_karaoke_wcag", "demo_qa_gates")


def test_dockerfile():
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    steps = re.sub(r"^#.*\n", "", text, flags=re.M)
    assert set(re.findall(r"^FROM (\S+)", steps, re.M)) == {"python:3.13-slim"}
    assert re.search(r"apt-get install -y --no-install-recommends ffmpeg &&", steps) and steps.count("apt-get install") == 1
    assert not re.search(r"kokoro|espeak|torch|cuda|playwright", steps, re.I)
    assert 'ENTRYPOINT ["framecraft"]' in steps and "HEALTHCHECK" in steps
    assert re.findall(r"^USER (\S+)", steps, re.M)[-1] == "framecraft" and steps.index("USER ") > steps.rindex("RUN ")
    for name in re.search(r"COPY (.+) \./", steps)[1].split():
        assert (ROOT / name).is_file()
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "*" in ignore and all(f"!{n}" in ignore for n in ("pyproject.toml", "README.md", "LICENSE", "NOTICE.md", "framecraft"))


def test_colab_notebook():
    nb = json.loads((ROOT / "notebooks/framecraft_colab.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["nbformat_minor"] >= 5 and nb["metadata"]["kernelspec"]["name"] == "python3"
    ids = [c["id"] for c in nb["cells"]]
    assert len(set(ids)) == len(ids) and all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", i) for i in ids)
    code = []
    for c in nb["cells"]:
        assert c["cell_type"] in ("code", "markdown") and isinstance(c["metadata"], dict)
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            code.append("".join(c["source"]))
            ast.parse("\n".join(x for x in code[-1].splitlines() if not x.startswith(("!", "%"))))
    text = "\n".join(code)
    assert "framecraft-studio[ffmpeg] @ git+https://github.com/always7895/framecraft@" in text
    assert text.index("framecraft doctor") < text.index("framecraft autopilot --demo") < text.index("Video(")
    assert not re.search(r"kokoro|token|api_key|drive\.mount", text, re.I)


@pytest.mark.parametrize("name", GIFS)
def test_showcase_gif(name):
    path = ROOT / "docs/assets" / f"{name}.gif"
    assert 50_000 < path.stat().st_size <= 1_200_000
    with Image.open(path) as im:
        assert im.format == "GIF" and im.is_animated and im.n_frames >= 12 and im.info["loop"] == 0
        first = im.convert("RGB").tobytes()
        im.seek(im.n_frames // 2)
        assert im.convert("RGB").tobytes() != first
    for readme in ("README.md", "README.zh-TW.md"):
        assert f"](docs/assets/{name}.gif)" in (ROOT / readme).read_text(encoding="utf-8")


def test_only_the_showcase_is_in_assets():
    assert sorted(p.stem for p in (ROOT / "docs/assets").iterdir()) == sorted(GIFS)
