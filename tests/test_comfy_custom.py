"""Workflows of the user against a fake ComfyUI."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from test_assembler import needs_font
from test_autopilot import brief

from framecraft.backends import comfy_custom as cc
from framecraft.backends.base import BackendError, JobSpec, StartEndFrameSpec
from framecraft.backends.comfy_custom import ComfyCustomBackend
from framecraft.backends.registry import native
from framecraft.media import probe, read_image, write_image
from framecraft.pipeline.autopilot import Autopilot

FLOWS = ROOT / "examples/comfy_workflows"
STILL = {"prompt": "6.inputs.text", "negative_prompt": "7.inputs.text", "seed": "3.inputs.seed", "width": "5.inputs.width", "height": "5.inputs.height"}
VIDEO = {"prompt": "6.inputs.text", "negative_prompt": "7.inputs.text", "seed": "3.inputs.seed", "width": "55.inputs.width", "height": "55.inputs.height",
         "frames": "55.inputs.length", "image": "52.inputs.image"}


def still(**kw):
    return JobSpec(**{"id": "a", "project": "p", "kind": "image", "prompt": "a boat", "seed": 9, "width": 64, "height": 96,
                      "params": {"workflow": str(FLOWS / "text_to_image_api.json"), "bind": STILL}, **kw})


def video(frames, **kw):
    return JobSpec(**{"id": "v", "project": "p", "kind": "video", "prompt": "wind", "width": 64, "height": 96, "num_frames": 9, "frames": StartEndFrameSpec.lock(frames[0]),
                      "params": {"workflow": str(FLOWS / "image_to_video_api.json"), "bind": VIDEO, "frame_step": 4}, **kw})


@pytest.fixture
def comfy(tmp_path, monkeypatch):
    known = {n["class_type"]: {} for f in FLOWS.glob("*.json") for n in json.loads(f.read_text(encoding="utf-8")).values()}
    seen = {"known": known, "log": [], "graph": None, "auth": set(), "running": [], "outputs": {}, "files": {}}
    rng = np.random.default_rng(1)
    for i in range(9):
        write_image(tmp_path / f"{i}.png", rng.integers(0, 255, (96, 64, 3), np.uint8))
        seen["files"][f"{i}.png"] = (tmp_path / f"{i}.png").read_bytes()
    seen["outputs"] = {"9": {"images": [{"filename": f"{i}.png", "subfolder": "", "type": "output"} for i in range(9)]}, "20": {"images": [{"filename": "0.png", "type": "temp"}]}}

    class H(BaseHTTPRequestHandler):
        def reply(self, body):
            seen["log"].append(self.path.split("?")[0])
            seen["auth"].add(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/prompt":
                seen["graph"] = json.loads(body)["prompt"]
            self.reply({"prompt_id": "p1", "node_errors": {}})

        def do_GET(self):
            if self.path == "/queue":
                self.reply({"queue_running": [[0, i, {}] for i in seen["running"]], "queue_pending": []})
            elif self.path == "/object_info":
                self.reply(seen["known"])
            elif self.path.startswith("/history"):
                self.reply({"p1": {"status": {"status_str": "success"}, "outputs": seen["outputs"]}})
            else:
                self.reply(next(v for k, v in seen["files"].items() if f"filename={k}&" in self.path))

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("FRAMECRAFT_COMFY_LOCAL_URL", f"http://127.0.0.1:{s.server_port}")
    yield seen
    s.shutdown()
    s.server_close()


# ---------- bind ----------
def test_values_are_put_into_a_copy_of_the_workflow(tmp_path, frame_files):
    meta = ComfyCustomBackend(tmp_path).plan(video(frame_files)).metadata
    g = meta["workflow"]
    assert (g["6"]["inputs"]["text"], g["3"]["inputs"]["seed"], g["55"]["inputs"]["width"], g["55"]["inputs"]["length"]) == ("wind", 0, 64, 9)
    assert g["7"]["inputs"]["text"].startswith("static")  # the job has no negative prompt, so the one of the file stays
    assert g["52"]["inputs"]["image"].startswith("framecraft_") and "首幀" not in json.dumps(g, ensure_ascii=False) and meta["not_bound"] == ["fps"]
    both = {**STILL, "prompt": ["6.inputs.text", "7.inputs.text"]}
    del both["negative_prompt"]
    g = ComfyCustomBackend(tmp_path).plan(still(params={**still().params, "bind": both})).metadata["workflow"]
    assert g["6"]["inputs"]["text"] == g["7"]["inputs"]["text"] == "a boat"


@pytest.mark.parametrize("bind, word", [
    ({"prompt": "99.inputs.text"}, "no node 99"), ({"prompt": "6.inputs.words"}, "no input words; it has text, clip"), ({"prompt": "6.text"}, "is not"),
    ({"mood": "6.inputs.text"}, "unknown value mood"),
    ({"prompt": "3.inputs.seed"}, "holds int, expected text"), ({"seed": "6.inputs.text"}, "holds str, expected a number"), ({"prompt": "6.inputs.clip"}, "connected to node 4"),
    ({"seed": "3.inputs.seed", "fps": "3.inputs.seed"}, "already bound to seed"), ({"image": "6.inputs.text"}, "no start frame"), ({"seed": 3}, "bind")])
def test_wrong_bindings_are_found_offline(tmp_path, bind, word):
    with pytest.raises(BackendError, match=word):
        ComfyCustomBackend(tmp_path).plan(still(params={**still().params, "bind": bind}))


def test_wrong_files_and_frames_are_found_offline(tmp_path, frame_files):
    b = ComfyCustomBackend(tmp_path)
    for name, text, word in (("a", '{"nodes": [], "links": []}', "Export \\(API\\)"), ("b", "{", "not JSON"), ("c", "[]", "no nodes"),
                             ("d", '{"1": {"inputs": {}}}', "without class_type")):
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(BackendError, match=word):
            b.plan(still(params={"workflow": str(tmp_path / name)}))
    with pytest.raises(BackendError, match="cannot read the workflow"):
        b.plan(still(params={"workflow": "nowhere.json"}))
    no_image = {k: v for k, v in VIDEO.items() if k != "image"}
    with pytest.raises(BackendError, match="bind has no image"):
        b.plan(video(frame_files, params={**video(frame_files).params, "bind": no_image}))
    with pytest.raises(BackendError, match="4n\\+1"):
        b.plan(video(frame_files, num_frames=8))
    assert native("custom", "video", {"frame_step": 4}, 48, 24) == (49, 24) and native("custom", "video", {}, 48, 24) == (48, 24)


# ---------- server ----------
def test_a_missing_node_stops_before_anything_is_sent(comfy, tmp_path, frame_files):
    del comfy["known"]["Wan22ImageToVideoLatent"], comfy["known"]["KSampler"]
    with pytest.raises(BackendError, match=r"lacks 2 node types: KSampler \(node 3\); Wan22ImageToVideoLatent \(node 55\)"):
        ComfyCustomBackend(tmp_path / "o").submit(video(frame_files))
    assert comfy["log"] == ["/queue", "/object_info"]
    comfy["known"].clear()
    with pytest.raises(BackendError, match="gave no node list"):
        ComfyCustomBackend(tmp_path / "o").submit(video(frame_files))


@needs_ffmpeg
def test_pictures_become_a_clip_and_a_busy_queue_is_respected(comfy, tmp_path, frame_files, monkeypatch):
    monkeypatch.setenv("FRAMECRAFT_COMFY_TOKEN", "remote-only")
    b = ComfyCustomBackend(tmp_path / "o", poll_s=0.01)
    comfy["running"] = ["x"]
    with pytest.raises(BackendError, match="already has 1 jobs"):
        b.submit(video(frame_files))
    comfy["running"] = []
    info = probe(b.submit(video(frame_files)).outputs[0])
    assert (info["frames"], info["width"], info["height"]) == (9, 64, 96) and comfy["auth"] == {None}
    assert comfy["log"].index("/object_info") < comfy["log"].index("/upload/image") < comfy["log"].index("/prompt") and comfy["graph"]["55"]["inputs"]["length"] == 9
    assert read_image(b.submit(still()).outputs[0]).shape == (96, 64, 3)
    with pytest.raises(BackendError, match="got 9 frames, expected 13"):
        b.submit(video(frame_files, num_frames=13))
    comfy["outputs"]["11"] = comfy["outputs"]["9"]
    with pytest.raises(BackendError, match="nodes 9, 11 all saved something"):
        b.submit(video(frame_files))
    assert b.submit(video(frame_files, params={**video(frame_files).params, "output": "9"})).status == "succeeded"
    comfy["outputs"] = {}
    with pytest.raises(BackendError, match="without a picture or video"):
        b.submit(video(frame_files))


@needs_ffmpeg
def test_a_video_file_is_brought_to_the_rate_of_the_job(comfy, tmp_path, frame_files, make_video):
    comfy["files"]["../clip.mp4".replace("/", "%2F")] = make_video(moving(16, 128, 192), fps=16).read_bytes()
    comfy["outputs"] = {"30": {"gifs": [{"filename": "../clip.mp4", "subfolder": "", "type": "output", "format": "video/h264-mp4"}]}}
    info = probe(ComfyCustomBackend(tmp_path / "o", poll_s=0.01).submit(video(frame_files, num_frames=21)).outputs[0])
    assert (info["frames"], info["fps"], info["width"], info["height"]) == (21, "24/1", 128, 192) and not (tmp_path / "clip.mp4").exists()


# ---------- pipeline ----------
@needs_ffmpeg
@needs_font
def test_cache_and_licence_in_the_pipeline(comfy, tmp_path, frame_files, make_video, monkeypatch):
    clip = make_video(moving(40, 540, 960), fps=24).read_bytes()
    comfy["files"]["clip.mp4"], comfy["outputs"] = clip, {"30": {"images": [{"filename": "clip.mp4", "subfolder": "", "type": "output"}], "animated": [True]}}
    flow = tmp_path / "flow.json"
    flow.write_text((FLOWS / "image_to_video_api.json").read_text(encoding="utf-8"), encoding="utf-8")

    def run(rights, bind=VIDEO, submit=True, **kw):
        shot = {"picture": "p", "cause": "c", "seconds": 1.5, "kind": "video", "engine": "custom", "start": str(frame_files[0]),
                "params": {"workflow": str(flow), "bind": bind, "frame_step": 4, "rights": rights}}
        fx = {"picture": "p", "cause": "c", "seconds": 1, "params": {"effect": "ribbons"}}
        start = [{"asset_id": "shot-02-start", "commercial_use": "allowed"}]
        r = Autopilot(brief(shots=[shot, fx], assets=start + kw.pop("assets", []), **kw), tmp_path / "o", submit=submit).run()
        return r, next(s for s in r["stages"] if s["name"] == "shots")["rendered"]

    r, _ = run({}, submit=False)
    assert r["status"] == "WAITING" and "--submit" in r["stages"][-1]["waiting"]["shot-02"] and comfy["log"] == []

    r, made = run({"model": "SVD", "license_id": "nc", "nc_restricted": True}, assets=[{"asset_id": "shot-02", "commercial_use": "allowed"}])
    assert "shot-02" in made and comfy["graph"]["55"]["inputs"]["length"] == 37
    assert r["error_code"] == "RIGHTS_BLOCKED" and "shot-02: commercial use forbidden" in r["stages"][-1]["detail"]  # a second declaration does not lift it
    a = {a["asset_id"]: a for a in json.loads((tmp_path / "o/provenance.json").read_text(encoding="utf-8"))["assets"]}["shot-02"]
    assert (a["provider"], a["model"], a["license_id"], a["origin"], a["parents"]) == ("custom", "SVD", "nc", "generated", ["shot-02-start"]) and len(a["workflow_sha256"]) == 64
    assert run({"nc_restricted": True}, intended_use="noncommercial")[0]["status"] == "HOLD"

    r, made = run({})
    assert r["error_code"] == "RIGHTS_BLOCKED" and "unknown" in r["stages"][-1]["detail"] and made == []  # new facts about the licence cost no rendering
    r, made = run({"nc_restricted": False, "license_id": "Apache-2.0"})
    assert r["status"] == "HOLD" and made == []

    flow.write_text(flow.read_text(encoding="utf-8").replace('"steps": 20', '"steps": 21'), encoding="utf-8")
    assert run({"nc_restricted": False})[1] == ["shot-02"] and run({"nc_restricted": False})[1] == []  # another workflow
    less = {k: v for k, v in VIDEO.items() if k != "seed"}
    assert run({"nc_restricted": False}, less)[1] == ["shot-02"]  # another binding
    monkeypatch.setattr(cc, "CACHE_VERSION", 2)
    assert run({"nc_restricted": False}, less)[1] == ["shot-02"]


def test_the_examples_are_clean_and_generic():
    for f in FLOWS.glob("*.json"):
        g = json.loads(f.read_text(encoding="utf-8"))
        assert all(v[0] in g for n in g.values() for v in n["inputs"].values() if isinstance(v, list))
        assert all("YOUR_" in v for n in g.values() for v in n["inputs"].values() if isinstance(v, str) and v.endswith(".safetensors"))
