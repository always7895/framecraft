import hashlib
import json
import shutil
import subprocess

import cv2
import numpy as np
import pytest
from conftest import ROOT, needs_ffmpeg
from pydantic import ValidationError

from framecraft.backends import threejs_fx as fx
from framecraft.backends.base import BackendError, JobSpec
from framecraft.media import contrast, luminance, probe, sha256_file


def test_spec_is_reproducible_and_rejects_bad_input():
    text = (ROOT / "examples/fx_scene.json").read_text(encoding="utf-8")
    a, b = (fx.SceneSpec.model_validate_json(text).resolve() for _ in range(2))
    assert a == b and (a["width"], a["height"]) == (1080, 1920)
    for bad in ({"typo": 1}, {"captions": [{"text": "x", "start": 0, "end": 96}]}, {"captions": [{"text": "x", "start": 5, "end": 4}]},
                {"subject": {"color": "red"}}, {"font_family": "x;}"}, {"captions": [{"text": t, "start": 0, "end": 9} for t in "ab"]}):
        with pytest.raises(ValidationError):
            fx.SceneSpec(**bad)


@pytest.mark.parametrize("color", ["#FFFFFF", "#F2C14E", "#1A1C1E", "#000000", "#C9D2D6"])
def test_caption_backing_holds_on_any_picture(color):
    r, *_, alpha = fx.caption_backing(color)[5:-1].split(",")
    text = luminance(fx.rgb(color))
    for bg in range(256):
        assert contrast(text, luminance([round(int(r) * float(alpha) + bg * (1 - float(alpha)))] * 3)) >= 4.5


def test_caption_backing_cannot_be_supplied():
    c = fx.Caption(text="x", start=0, end=1, backing="rgba(0,0,0,0)")
    assert c.backing == fx.caption_backing("#FFFFFF")


def test_shaders_have_no_clock_or_unseeded_random():
    for name in ("shaders.js", "scene_engine.html", "remotion_template/src/ThreeFxScene.tsx"):
        code = "\n".join(x.split("//")[0] for x in (fx.WEB / name).read_text(encoding="utf-8").splitlines())
        for banned in ("Math.random", "Date.", "performance.now", "requestAnimationFrame", "useFrame(", "THREE.Clock"):
            assert banned not in code, (name, banned)


@pytest.mark.skipif(not shutil.which("node"), reason="node not installed")
def test_generator_matches_javascript(tmp_path):
    seeds = [0, 1, 20260101, 2**31, 2**32 - 1]
    m = tmp_path / "shaders.mjs"
    shutil.copyfile(fx.WEB / "shaders.js", m)
    js = f"import {{mulberry32}} from {json.dumps(m.as_uri())}; console.log(JSON.stringify({seeds}.map(s => {{const r = mulberry32(s); return Array.from({{length: 50}}, r)}})))"
    out = subprocess.run(["node", "--input-type=module", "-e", js], capture_output=True, text=True, check=True).stdout
    want = []
    for s in seeds:
        g = fx.mulberry32(s)
        want.append([next(g) for _ in range(50)])
    assert json.loads(out) == want
    assert all(0 <= v < 1 for row in want for v in row)


def test_backend_plan_takes_size_and_length_from_the_job(tmp_path):
    b, job = fx.ThreeJsBackend(tmp_path), {"id": "f", "project": "a", "kind": "fx"}
    p = b.plan(JobSpec(**job, seed=9, num_frames=10, params={"total_frames": 99, "seed": 1})).metadata["spec"]
    assert (p["total_frames"], p["seed"]) == (10, 9)
    for bad in ({"width": 720, "height": 1280}, {"params": {"typo": 1}}):
        with pytest.raises(BackendError):
            b.plan(JobSpec(**job, **bad))


@pytest.fixture(scope="module")
def spec():
    pw = pytest.importorskip("playwright.sync_api")
    try:
        with pw.sync_playwright() as p:
            p.chromium.launch().close()
    except pw.Error:
        pytest.skip("Chromium not installed")
    return fx.SceneSpec(seed=3, total_frames=6, captions=[{"text": "雲端 CLOUD", "start": 0, "end": 2, "fade": 0}])


def test_frames_do_not_depend_on_order_or_session(spec):
    digest = lambda f, i: hashlib.sha256(f(i)).hexdigest()  # noqa: E731
    with fx.renderer(spec) as f:
        a = {i: digest(f, i) for i in (0, 3, 5)}
        assert "SwiftShader" in f.gpu()  # CPU rasteriser: no GPU was used
        with pytest.raises(Exception, match="outside"):
            f(6)
    with fx.renderer(spec) as f:
        b = {i: digest(f, i) for i in (5, 0, 3)}
    assert a == b and len(set(a.values())) == 3


def test_caption_changes_only_the_safe_area(spec):
    shots = []
    for s in (spec, spec.model_copy(update={"captions": ()})):
        with fx.renderer(s) as f:
            shots.append(cv2.imdecode(np.frombuffer(f(0), np.uint8), cv2.IMREAD_COLOR).astype(int))
    assert shots[0].shape == (1920, 1080, 3) and shots[1].std() > 10
    y, x = np.nonzero(np.abs(shots[0] - shots[1]).max(axis=2) > 60)
    a = spec.safe_area
    assert len(y) and y.min() >= a.top * 1920 and y.max() <= (1 - a.bottom) * 1920 and x.min() >= a.left * 1080 and x.max() <= (1 - a.right) * 1080


@needs_ffmpeg
def test_render_to_mp4(spec, tmp_path):
    r = fx.ThreeJsBackend(tmp_path).submit(JobSpec(id="clip", project="a", kind="fx", width=1920, height=1080, num_frames=3))
    info = probe(r.outputs[0])
    assert (info["width"], info["height"], info["frames"], info["fps"]) == (1920, 1080, 3, "24/1")


def test_vendored_three_matches_the_notice():
    vendor = fx.WEB / "vendor"
    digest = hashlib.sha256((vendor / "three.module.min.js").read_bytes()).hexdigest()
    assert digest in (ROOT / "NOTICE.md").read_text(encoding="utf-8") and "MIT" in (vendor / "THREE_LICENSE").read_text(encoding="utf-8")
    assert hashlib.sha256((vendor / "GLTFLoader.min.js").read_bytes()).hexdigest() in (ROOT / "NOTICE.md").read_text(encoding="utf-8")


# ---------- GLB subjects ----------
def make_glb(path):
    """A 2 x 1 quad with an embedded half red, half blue PNG texture."""
    import struct
    texture = np.zeros((8, 8, 3), np.uint8)
    texture[:, :4], texture[:, 4:] = (0, 0, 255), (255, 0, 0)  # BGR
    png = cv2.imencode(".png", texture)[1].tobytes()
    pos = np.array([[-1, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 1, 0]], "<f4").tobytes()
    uv, index = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], "<f4").tobytes(), np.array([0, 1, 2, 0, 2, 3], "<u2").tobytes()
    views, blob = [], b""
    for part in (pos, uv, index, png):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(part)})
        blob += part + b"\0" * (-len(part) % 4)
    doc = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}], "buffers": [{"byteLength": len(blob)}], "bufferViews": views,
           "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3", "min": [-1, 0, 0], "max": [1, 1, 0]},
                         {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"}, {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
           "images": [{"bufferView": 3, "mimeType": "image/png"}], "textures": [{"source": 0}],
           "materials": [{"doubleSided": True, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0}}],
           "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}]}
    text = json.dumps(doc).encode()
    text += b" " * (-len(text) % 4)
    path.write_bytes(struct.pack("<III", 0x46546C67, 2, 28 + len(text) + len(blob)) + struct.pack("<II", len(text), 0x4E4F534A) + text
                     + struct.pack("<II", len(blob), 0x004E4942) + blob)
    return fx.Subject(glb=path, glb_sha256=sha256_file(path))


def test_glb_is_locked_and_its_path_stays_private(tmp_path):
    subject = make_glb(tmp_path / "模型.glb")
    b = fx.ThreeJsBackend(tmp_path / "out")
    job = JobSpec(id="g", project="a", kind="fx", params={"subject": subject.model_dump(mode="json")})
    p = b.plan(job).metadata["spec"]
    assert p["subject"]["glb_sha256"] == subject.glb_sha256 and "模型" not in json.dumps(p, ensure_ascii=False)
    subject.glb.write_bytes(b"x")
    with pytest.raises(BackendError, match="hash mismatch"):
        b.plan(job)
    with pytest.raises(ValidationError, match="together"):
        fx.Subject(glb=subject.glb)


def test_glb_renders_with_its_own_texture(spec, tmp_path):
    s = fx.SceneSpec(total_frames=4, subject=make_glb(tmp_path / "模型.glb"), camera={"orbit_deg": 0, "spin_deg": 0},
                     effects={"caustics": 0, "volumetric": 0, "particles": 0}, palette={"key": "#FFFFFF", "accent": "#FFFFFF"})
    with fx.renderer(s) as f:
        first, again = f(0), (f(3), f(0))[1]
    assert first == again
    im = cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_COLOR).astype(int)
    b, _, r = np.moveaxis(im, 2, 0)
    red, blue = np.nonzero(r > b + 60)[1], np.nonzero(b > r + 60)[1]
    assert len(red) > 5000 and len(blue) > 5000 and red.mean() < 540 < blue.mean()
