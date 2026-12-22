import json
import random
import threading
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from conftest import needs_ffmpeg
from pydantic import ValidationError

from framecraft.backends.base import BackendError, JobSpec, StartEndFrameSpec
from framecraft.backends.colab import BLENDER, COMFY, ColabBackend, fill
from framecraft.backends.comfy_remote import ComfyRemoteBackend, build_workflow
from framecraft.backends.flow import FlowBackend, FlowGate, FlowHalted, FlowNotReady, FlowPolicy, next_slot
from framecraft.media import probe, read_image, sha256_file, write_image

T0 = datetime(2026, 1, 5, 1, tzinfo=UTC).timestamp()  # 09:00 at UTC+8


class Clock:
    def __init__(self):
        self.t = T0

    def __call__(self):
        return self.t


class FakeFlow:
    def __init__(self, balance=1000):
        self.balance, self.sent, self.fail = balance, [], False

    def read_balance(self):
        return self.balance

    def send(self, payload):
        self.sent.append(payload)
        self.balance -= payload["credits"]
        if self.fail:
            raise ConnectionError("lost connection after sending")
        return f"r{len(self.sent)}"


@pytest.fixture
def flow(tmp_path):
    clock, remote = Clock(), FakeFlow()
    return FlowBackend(FlowGate(tmp_path / "s.json", clock=clock), remote), clock, remote


def video(frames, i=0, project="a", **kw):
    return JobSpec(**{"id": f"j{i}", "project": project, "kind": "video", "prompt": "steam rises", "frames": StartEndFrameSpec.lock(*frames), **kw})


# ---------- frame locks ----------
def test_frame_lock_detects_replaced_file(frame_files):
    spec = StartEndFrameSpec.lock(*frame_files)
    assert spec.errors() == []
    write_image(frame_files[1], np.zeros((8, 8, 3), np.uint8))
    assert spec.errors() == ["end frame hash mismatch: 尾幀.png"]
    frame_files[0].unlink()
    assert len(spec.errors()) == 2


def test_frame_lock_rejects_identical_or_half_pair(frame_files):
    with pytest.raises(ValidationError, match="identical"):
        StartEndFrameSpec.lock(frame_files[0], frame_files[0])
    with pytest.raises(ValidationError, match="together"):
        StartEndFrameSpec(start=frame_files[0], start_sha256="a" * 64, end=frame_files[1])


@pytest.mark.parametrize("bad", ["../x", "a/b", "", "a b", "C:x"])
def test_ids_cannot_be_paths(bad):
    with pytest.raises(ValidationError):
        JobSpec(id=bad, project="a", kind="fx")


# ---------- Flow ----------
def test_flow_spacing_mutex_and_ledger(flow, frame_files):
    b, clock, remote = flow
    assert b.submit(video(frame_files, 0)).credits_spent == 24
    clock.t += 240
    with pytest.raises(FlowNotReady, match="next slot") as e:
        b.submit(video(frame_files, 1, "b"))
    assert e.value.retry_at == T0 + 241
    clock.t += 1
    with pytest.raises(FlowNotReady, match="busy with j0"):
        b.submit(video(frame_files, 1))
    b.gate.release("a", "j0")
    b.submit(video(frame_files, 1))
    with pytest.raises(BackendError, match="already sent"):
        b.submit(video(frame_files, 1, "c"))
    assert remote.balance == 1000 - 48 and len(remote.sent) == 2
    assert set(remote.sent[0]) >= {"start", "start_sha256", "end", "end_sha256"}


def test_flow_wave_cooldown_lets_free_edits_through(flow, frame_files):
    b, clock, _ = flow
    for i in range(5):
        b.submit(video(frame_files, i, f"p{i}"))
        clock.t += 241
    with pytest.raises(FlowNotReady) as e:
        b.submit(video(frame_files, 5, "p5"))
    assert e.value.retry_at == T0 + 4 * 241 + 3000
    edit = JobSpec(id="e1", project="p6", kind="image_edit", prompt="remove one cup", edit_from=frame_files[0], edit_from_sha256=sha256_file(frame_files[0]))
    assert b.submit(edit).credits_spent == 0
    clock.t = e.value.retry_at
    b.submit(video(frame_files, 5, "p5"))


def test_flow_topup_once_per_local_day(flow):
    gate, clock = flow[0].gate, flow[1]
    gate.observe(100)
    gate.observe(150)
    with pytest.raises(FlowHalted, match="not conserved"):
        gate.observe(200)
    assert gate.state() == "HALTED"
    with pytest.raises(FlowHalted):
        gate.observe(150)
    gate.clear_halt(200, "checked the billing page")
    clock.t += 15 * 3600  # past local midnight
    gate.observe(250)
    clock.t += 3 * 86400  # three unseen days may bring three top-ups
    gate.observe(400)


@pytest.mark.parametrize("delta", [-24, -1, 1, 26, 49, 51, 100])
def test_flow_unexplained_change_halts_before_sending(flow, frame_files, delta):
    b, _, remote = flow
    b.gate.observe(1000)
    remote.balance += delta
    with pytest.raises(FlowHalted):
        b.submit(video(frame_files))
    assert remote.sent == []


@pytest.mark.parametrize("charged", [True, False])
def test_flow_uncertain_send_is_never_repeated_and_balance_settles_it(flow, frame_files, charged):
    b, clock, remote = flow
    remote.fail = True
    with pytest.raises(ConnectionError):
        b.submit(video(frame_files))
    assert b.gate.state() == "SENDING"
    if not charged:
        remote.balance += 24
    remote.fail = False
    clock.t += 241
    with pytest.raises(BackendError, match="already sent"):
        b.submit(video(frame_files))
    b.submit(video(frame_files, 1, "b"))
    assert b.gate.state() == "READY" and len(remote.sent) == 2


def test_flow_refuses_without_credits_lock_or_frames(flow, frame_files, tmp_path):
    b, _, remote = flow
    remote.balance = 23
    with pytest.raises(BackendError, match="below cost"):
        b.submit(video(frame_files))
    with b.gate.locked(), pytest.raises(FlowNotReady, match="another process"):
        b.submit(video(frame_files))
    with pytest.raises(BackendError, match="start_only"):
        b.plan(video(frame_files[:1]))
    b.plan(video(frame_files[:1], params={"start_only": True}))
    with pytest.raises(BackendError, match="no FlowTransport"):
        FlowBackend(b.gate).submit(video(frame_files))
    assert remote.sent == []


@pytest.mark.parametrize("seed", range(20))
def test_flow_random_walk_keeps_every_invariant(tmp_path, frame_files, seed):
    rng, clock, remote = random.Random(seed), Clock(), FakeFlow(600)
    b = FlowBackend(FlowGate(tmp_path / "s.json", clock=clock), remote)
    topups, sent = {}, []
    for i in range(60):
        day = b.gate.day(clock.t)
        if day not in topups and rng.random() < 0.3:
            topups[day] = 50
            remote.balance += 50
        try:
            b.submit(video(frame_files, i, f"p{i}"))
            sent.append(clock.t)
        except FlowNotReady:
            pass
        except BackendError as e:
            assert "below cost" in str(e)
        clock.t += rng.choice([30, 241, 700, 3000, 20000])
    assert remote.balance == 600 + sum(topups.values()) - 24 * len(sent) >= 0
    assert all(y - x >= 241 for x, y in zip(sent, sent[1:]))
    assert all(max(y - x for x, y in zip(w, w[1:])) >= 3000 for i in range(len(sent) - 5) if (w := sent[i:i + 6]))


def test_next_slot_counts_a_long_pause_as_a_new_wave():
    p = FlowPolicy(wave_max=2)
    assert next_slot(p, [], True, 5) == 5
    assert next_slot(p, [(0, True), (3000, True)], True, 3300) == 3300
    assert next_slot(p, [(0, True), (300, True)], True, 600) == 3300
    assert next_slot(p, [(0, True), (300, True)], False, 600) == 600


# ---------- ComfyUI ----------
def wan(frames, i=0, **kw):
    return video(frames, i, **{"width": 32, "height": 64, "num_frames": 5, "fps": 16, **kw})


def test_workflow_links_and_end_frame(frame_files):
    g = build_workflow(wan(frame_files))
    for node in g.values():
        for v in node["inputs"].values():
            if isinstance(v, list):
                assert v[0] in g
    assert g["flf"]["inputs"]["end_image"] == ["end", 0]
    assert "首幀" not in json.dumps(g, ensure_ascii=False)
    assert "end" not in build_workflow(wan(frame_files[:1]))


def test_comfy_reports_all_size_problems_at_once(tmp_path, frame_files):
    errors = ComfyRemoteBackend(tmp_path).validate(video(frame_files, prompt=" ", num_frames=96))
    assert len(errors) == 3


def test_comfy_refuses_local_and_plain_http(tmp_path):
    for url in ("http://127.0.0.1:8188", "http://localhost:8188", "http://gpu.example.com"):
        with pytest.raises(BackendError):
            ComfyRemoteBackend(tmp_path, url)


@pytest.fixture
def comfy_server(tmp_path):
    seen = {"auth": set(), "uploads": 0, "redirect": False, "images": 5}
    write_image(tmp_path / "f.png", np.full((64, 32, 3), 90, np.uint8))
    png = (tmp_path / "f.png").read_bytes()

    class H(BaseHTTPRequestHandler):
        def reply(self, body):
            seen["auth"].add(self.headers.get("Authorization"))
            self.send_response(302 if seen["redirect"] else 200)
            if seen["redirect"]:
                self.send_header("Location", "https://other.example.com/")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen["uploads"] += self.path == "/upload/image"
            self.reply(b'{"prompt_id": "p1", "node_errors": {}}')

        def do_GET(self):
            if self.path.startswith("/history"):
                images = [{"filename": f"../../evil{i}.png", "subfolder": "", "type": "output"} for i in range(seen["images"])]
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
def test_comfy_round_trip(comfy_server, tmp_path, frame_files):
    url, seen = comfy_server
    b = ComfyRemoteBackend(tmp_path / "out", url, "test-token", allow_loopback=True, poll_s=0.01)
    r = b.submit(wan(frame_files))
    assert probe(r.outputs[0])["frames"] == 5 and seen["uploads"] == 2 and seen["auth"] == {"Bearer test-token"}
    assert not list(tmp_path.rglob("evil*"))
    seen["images"] = 4
    with pytest.raises(BackendError, match="got 4 frames"):
        b.submit(wan(frame_files, 1))
    seen["redirect"] = True
    with pytest.raises(BackendError, match="302"):
        b.submit(wan(frame_files, 2))


# ---------- Colab ----------
@pytest.mark.parametrize("path", [BLENDER, COMFY], ids=lambda p: p.stem)
def test_notebook_is_clean_and_compiles(path):
    nb = json.loads(path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            assert c["outputs"] == [] and c["execution_count"] is None
            compile("".join(c["source"]), path.name, "exec")


def test_blender_scene_script_compiles():
    nb = json.loads(BLENDER.read_text(encoding="utf-8"))
    cell = next(s for c in nb["cells"] if "SCENE = r" in (s := "".join(c["source"])))
    compile(cell.split('"""')[1], "scene.py", "exec")


def test_comfy_template_matches_the_workflow_builder(frame_files):
    nb = json.loads(COMFY.read_text(encoding="utf-8"))
    scope = {}
    exec("".join(next(c for c in nb["cells"] if c["metadata"].get("tags"))["source"]), scope)
    d = scope["JOB"]
    job = video(frame_files, prompt=d["workflow"]["pos"]["inputs"]["text"], negative_prompt=d["workflow"]["neg"]["inputs"]["text"],
                width=d["width"], height=d["height"], num_frames=d["num_frames"], id=d["id"])
    want = build_workflow(job)
    for slot in ("start", "end"):
        want[slot]["inputs"]["image"] = f"{slot}.png"
    assert d["workflow"] == want


def test_colab_bundle(tmp_path, frame_files):
    tricky = 'quote \' " """ and \\ and 中文'
    b = ColabBackend(tmp_path / "jobs")
    r = b.submit(wan(frame_files, prompt=tricky))
    assert r.status == "planned" and len(r.outputs) == 3
    text = r.outputs[0].read_text(encoding="utf-8")
    assert tmp_path.name not in text
    scope = {}
    exec("".join(next(c for c in json.loads(text)["cells"] if c["metadata"].get("tags"))["source"]), scope)
    assert scope["JOB"]["workflow"]["pos"]["inputs"]["text"] == tricky
    assert {p.name: sha256_file(p) for p in r.outputs[1:]} == scope["JOB"]["inputs"]
    assert (read_image(r.outputs[1]) == read_image(frame_files[0])).all()
    with pytest.raises(BackendError, match="already exists"):
        b.submit(wan(frame_files))


def test_colab_scene_params(tmp_path):
    b = ColabBackend(tmp_path)
    job = {"id": "s", "project": "a", "kind": "scene3d"}
    assert b.plan(JobSpec(**job, params={"model_glb": "cup.glb"})).metadata["job"]["samples"] == 128
    for bad in ({"model_glb": "../x.glb"}, {"samples": 0}, {"typo": 1}):
        with pytest.raises(BackendError):
            b.plan(JobSpec(**job, params=bad))


def test_fill_needs_one_parameter_cell(tmp_path):
    p = tmp_path / "n.ipynb"
    p.write_text('{"cells": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="exactly one"):
        fill(p, {})
