import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from conftest import ROOT, needs_ffmpeg
from pydantic import ValidationError

from framecraft.backends import diffusers_local as dl
from framecraft.backends import manim_fx as mx
from framecraft.backends.base import BackendError, JobSpec, StartEndFrameSpec
from framecraft.backends.blender_local import BlenderLocalBackend, scene_script
from framecraft.backends.colab import ColabBackend
from framecraft.backends.comfy_local import ComfyLocalBackend
from framecraft.backends.comfy_remote import LOADERS, build_workflow, is_local
from framecraft.media import probe, write_image


def video(frames=(), **kw):
    return JobSpec(**{"id": "j", "project": "a", "kind": "video", "prompt": "waves reach the rocks", "width": 64, "height": 96, "num_frames": 9, "fps": 16,
                      "frames": StartEndFrameSpec.lock(*frames) if frames else None, **kw})


# ---------- workflows ----------
@pytest.mark.parametrize("engine", ["wan", "ltx", "cogvideox"])
@pytest.mark.parametrize("count", [1, 2])
def test_every_engine_builds_a_closed_graph(frame_files, engine, count):
    g = build_workflow(video(frame_files[:count], params={"engine": engine}))
    used = {v[0] for node in g.values() for v in node["inputs"].values() if isinstance(v, list)}
    assert used == set(g) - {"save"}  # no dangling link, no orphan node
    assert sum(n["class_type"] == "LoadImage" for n in g.values()) == count
    assert "首幀" not in json.dumps(g, ensure_ascii=False)


def test_ltx_guides_first_and_last_frame_and_crops_them(frame_files):
    g = build_workflow(video(frame_files, params={"engine": "ltx"}))
    assert (g["guide"]["inputs"]["frame_idx"], g["guide_end"]["inputs"]["frame_idx"]) == (0, -1)
    assert g["decode"]["inputs"]["samples"] == ["crop", 2]


def test_engine_params_are_checked(tmp_path, frame_files):
    b = ComfyLocalBackend(tmp_path)
    g = b.plan(video(frame_files, params={"files": {"high": "mine.safetensors"}, "steps": 8})).metadata["workflow"]
    assert g["high"]["inputs"]["unet_name"] == "mine.safetensors" and g["sample_high"]["inputs"]["end_at_step"] == 4
    assert all(cls in {n["class_type"] for e in ("wan", "cogvideox") for n in build_workflow(video(frame_files, params={"engine": e})).values()}
               | {"CheckpointLoaderSimple"} for cls in LOADERS)
    for bad, msg in (({"engine": "sora"}, "engine"), ({"files": {"sample_high": "x"}}, "unknown loader"), ({"typo": 1}, "typo")):
        with pytest.raises(BackendError, match=msg):
            b.plan(video(frame_files, params=bad))
    with pytest.raises(BackendError, match="multiple of 32.*8n"):
        b.plan(video(frame_files, width=48, num_frames=5, params={"engine": "ltx"}))
    with pytest.raises(BackendError, match="default Wan or FLUX"):
        ColabBackend(tmp_path).plan(video(frame_files, params={"engine": "ltx"}))


# ---------- local ComfyUI ----------
@pytest.mark.parametrize("url, local", [("http://127.0.0.1:8188", True), ("http://localhost:1", True), ("http://[::1]:8188", True), ("http://127.example.com", False),
                                        ("http://localhost.example.com", False), ("https://gpu.example.com", False)])
def test_is_local(url, local, tmp_path):
    assert is_local(url) == local
    if not local:
        with pytest.raises(BackendError, match="only talks to this machine"):
            ComfyLocalBackend(tmp_path, url)


@pytest.fixture
def comfy(tmp_path):
    seen = {"running": [], "pending": [], "auth": set(), "prompts": 0}
    write_image(tmp_path / "f.png", np.full((96, 64, 3), 90, np.uint8))
    png = (tmp_path / "f.png").read_bytes()

    class H(BaseHTTPRequestHandler):
        def reply(self, body):
            seen["auth"].add(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen["prompts"] += self.path == "/prompt"
            self.reply(b'{"prompt_id": "p1", "node_errors": {}}')

        def do_GET(self):
            if self.path == "/queue":
                self.reply(json.dumps({"queue_running": [[0, i, {}] for i in seen["running"]], "queue_pending": [[1, i, {}] for i in seen["pending"]]}).encode())
            elif self.path.startswith("/history"):
                images = [{"filename": f"{i}.png", "subfolder": "", "type": "output"} for i in range(9)]
                self.reply(json.dumps({"p1": {"status": {"status_str": "success"}, "outputs": {"save": {"images": images}}}}).encode())
            else:
                self.reply(png)

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{s.server_port}", seen
    s.shutdown()
    s.server_close()


@needs_ffmpeg
def test_comfy_local_waits_for_a_free_queue_and_keeps_the_remote_token(comfy, tmp_path, frame_files, monkeypatch):
    url, seen = comfy
    monkeypatch.setenv("FRAMECRAFT_COMFY_TOKEN", "remote-only")
    monkeypatch.setenv("FRAMECRAFT_COMFY_LOCAL_URL", url)
    b, job = ComfyLocalBackend(tmp_path / "out", poll_s=0.01), video(frame_files[:1], params={"engine": "ltx"}, height=96)
    seen["running"], seen["pending"] = ["x"], ["y"]
    assert b.queue_status() == {"running": ["x"], "pending": ["y"]}
    with pytest.raises(BackendError, match="already has 2 jobs"):
        b.submit(job)
    assert seen["prompts"] == 0
    seen["running"], seen["pending"] = [], []
    assert probe(b.submit(job).outputs[0])["frames"] == 9
    assert seen["auth"] == {None}


def test_comfy_local_offline(tmp_path, frame_files):
    b = ComfyLocalBackend(tmp_path, "http://127.0.0.1:9")
    b.plan(video(frame_files))
    with pytest.raises(BackendError, match="unreachable"):
        b.submit(video(frame_files))


# ---------- Diffusers ----------
def test_diffusers_plan_picks_the_model_by_frames(tmp_path, frame_files):
    b = dl.DiffusersLocalBackend(tmp_path)
    got = {n: b.plan(video(frame_files[:n])).metadata["recipe"]["model"] for n in (0, 1, 2)}
    assert "T2V" in got[0] and "I2V" in got[1] and "FLF2V" in got[2]
    meta = b.plan(video(frame_files, params={"engine": "ltx"})).metadata
    assert meta["recipe"]["pipeline"] == "LTXConditionPipeline" and meta["command"][1:3] == ["-m", "framecraft.backends.diffusers_local"]
    for kw, msg in (({"params": {"engine": "cogvideox"}}, "no end-frame"), ({"num_frames": 8}, "4n"), ({"width": 50}, "multiple of 16"), ({"params": {"engine": "x"}}, "engine")):
        with pytest.raises(BackendError, match=msg):
            b.plan(video(frame_files, **kw))


def test_planning_never_imports_torch():
    code = "import sys, framecraft.cli, framecraft.backends.diffusers_local, framecraft.backends.manim_fx\n" \
           "print([x for x in ('torch', 'diffusers', 'manim') if x in sys.modules])"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip() == "[]"


FAKE_TORCH = '''
bfloat16, float32 = "bf16", "f32"
class Generator:
    def __init__(self, device): pass
    def manual_seed(self, s): self.seed = s; return self
'''
FAKE_DIFFUSERS = '''
import json, sys, types
import numpy as np
class Pipe:
    vae = types.SimpleNamespace(enable_tiling=lambda: None)
    @classmethod
    def from_pretrained(cls, repo, **kw):
        assert len(kw["revision"]) == 40
        return cls()
    def enable_model_cpu_offload(self): pass
    def __call__(self, *, image, last_image, num_frames, height, width, generator, **kw):
        assert image.size == last_image.size == (width, height) and kw["output_type"] == "np"
        n = num_frames - ("SHORT" in kw["prompt"])
        return types.SimpleNamespace(frames=[np.linspace(0, 1, n)[:, None, None, None] * np.ones((1, height, width, 3))])
WanImageToVideoPipeline = AutoencoderKLWan = Pipe
'''


@needs_ffmpeg
def test_diffusers_submit_runs_in_its_own_process(tmp_path, frame_files, monkeypatch):
    stub = tmp_path / "stub"
    stub.mkdir()
    (stub / "torch.py").write_text(FAKE_TORCH, encoding="utf-8")
    (stub / "diffusers.py").write_text(FAKE_DIFFUSERS, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(stub))
    b = dl.DiffusersLocalBackend(tmp_path / "輸出")
    info = probe(b.submit(video(frame_files)).outputs[0])
    assert (info["frames"], info["width"], info["height"], info["fps"]) == (9, 64, 96, "16/1")
    with pytest.raises(BackendError, match="returned 8 frames"):
        b.submit(video(frame_files, id="short", prompt="SHORT"))


def test_diffusers_cli_is_a_dry_run_by_default(tmp_path, frame_files, capsys):
    f = tmp_path / "job.json"
    f.write_text(video(frame_files).model_dump_json(), encoding="utf-8")
    assert dl.main([str(f), "--out", str(tmp_path / "x.mp4")]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "start_end" and not (tmp_path / "x.mp4").exists()


# ---------- Blender ----------
FAKE_BLENDER = '''
import json, sys
import numpy as np
sys.path.insert(0, ROOT)
from framecraft.media import write_image
job, frames = json.load(open(sys.argv[1], encoding="utf-8")), sys.argv[2]
from pathlib import Path
for i in range(1, job["num_frames"] + 1):
    f = Path(frames) / f"{i:05d}.png"
    if not f.exists():
        write_image(f, np.full((job["height"], job["width"], 3), i * 20, np.uint8))
        if job["seed"] == 1:
            sys.exit(3)
'''


@needs_ffmpeg
def test_blender_local_shares_the_job_and_script_with_colab(tmp_path, monkeypatch):
    job = JobSpec(id="s", project="a", kind="scene3d", width=64, height=96, num_frames=3, params={"samples": 8})
    b = BlenderLocalBackend(tmp_path / "out", "blender")
    plan = b.plan(job).metadata
    assert plan["job"] == ColabBackend(tmp_path).plan(job).metadata["job"]
    assert plan["command"][:2] == ["blender", "-b"] and plan["command"][-1] == "CPU"
    compile(scene_script(), "scene.py", "exec")

    fake = tmp_path / "fake.py"
    fake.write_text(FAKE_BLENDER.replace("ROOT", repr(str(ROOT))), encoding="utf-8")
    monkeypatch.setattr(BlenderLocalBackend, "command", lambda self, j: [sys.executable, str(fake), str(self.out_dir / j.id / "job.json"), str(self.out_dir / j.id / "frames")])
    assert probe(b.submit(job).outputs[0])["frames"] == 3
    with pytest.raises(BackendError, match="other parameters"):
        b.submit(job.model_copy(update={"num_frames": 2}))
    stopped = job.model_copy(update={"id": "resume", "seed": 1})
    for left in ("1 of 3", "2 of 3", "3 of 3"):  # each run is cut off after one frame
        with pytest.raises(BackendError, match=left):
            b.submit(stopped)
    assert b.submit(stopped).status == "succeeded"
    with pytest.raises(BackendError, match="put cup.glb"):
        b.submit(job.model_copy(update={"id": "m", "params": {"model_glb": "cup.glb"}}))


def test_blender_missing_is_explained(tmp_path, monkeypatch):
    monkeypatch.delenv("FRAMECRAFT_BLENDER", raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)
    b, job = BlenderLocalBackend(tmp_path), JobSpec(id="s", project="a", kind="scene3d")
    b.plan(job)
    with pytest.raises(BackendError, match="Blender not found"):
        b.submit(job)


# ---------- Manim ----------
def test_manim_spec_and_command(tmp_path):
    spec = mx.ManimSpec.model_validate_json((ROOT / "examples/manim_bars.json").read_text(encoding="utf-8"))
    cmd = mx.command(spec, "w", "python")
    assert cmd[:4] == ["python", "-m", "manim", "render"] and "1080,1920" in cmd
    assert "1920,1080" in mx.command(spec.model_copy(update={"aspect": "16:9"}), "w", "python")
    compile(mx.SCENES.read_text(encoding="utf-8"), "scene.py", "exec")
    base = {"kind": "bars", "title": "t", "labels": ["a", "b"], "values": [1, 2]}
    for bad in ({"values": [1]}, {"values": [1, -1]}, {"values": [0, 0]}, {"values": [1, float("nan")]}, {"kind": "steps"}, {"labels": ["a", " "]}, {"frames": 8}, {"typo": 1}):
        with pytest.raises(ValidationError):
            mx.ManimSpec(**{**base, "frames": 48, **bad})
    b = mx.ManimBackend(tmp_path)
    job = JobSpec(id="m", project="a", kind="fx", width=1920, height=1080, num_frames=48, params=base)
    assert b.plan(job).metadata["spec"]["aspect"] == "16:9"
    with pytest.raises(BackendError, match="not one of"):
        b.plan(job.model_copy(update={"width": 640}))


FAKE_MANIM = '''
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, ROOT)
from framecraft.media import Encoder
here = Path.cwd()
assert (here / "scene.py").exists()
s = json.loads((here / "spec.json").read_text(encoding="utf-8"))
out = here / "media/videos/scene"
out.mkdir(parents=True)
n = s["frames"] - (s["title"] == "short")
with Encoder(out / "clip.mp4", s["width"], s["height"], s["fps"]) as e:
    for i in range(n):
        e.write(np.full((s["height"], s["width"], 3), i, np.uint8).tobytes())
'''


@needs_ffmpeg
def test_manim_result_is_checked_frame_by_frame(tmp_path, monkeypatch):
    fake = tmp_path / "fake.py"
    fake.write_text(FAKE_MANIM.replace("ROOT", repr(str(ROOT))), encoding="utf-8")
    monkeypatch.setattr(mx, "command", lambda *a: [sys.executable, str(fake)])
    params = {"kind": "steps", "title": "步驟", "labels": ["一", "二"]}
    job = JobSpec(id="m", project="a", kind="fx", num_frames=12, params=params)
    b = mx.ManimBackend(tmp_path / "out")
    assert probe(b.submit(job).outputs[0])["frames"] == 12
    with pytest.raises(BackendError, match="11 frames; expected 12"):
        b.submit(job.model_copy(update={"params": {**params, "title": "short"}}))
    monkeypatch.setattr(mx, "command", lambda *a: [sys.executable, "-c", "raise SystemExit('No module named manim')"])
    with pytest.raises(BackendError, match="pip install"):
        b.submit(job)
