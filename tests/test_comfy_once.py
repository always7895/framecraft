"""The same job goes to ComfyUI once, whatever breaks off in between. Against a fake server that keeps a queue and a history."""
import json
import subprocess
import sys
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from conftest import ROOT
from test_autopilot import brief

from framecraft import cli
from framecraft.backends.base import BackendError, JobSpec
from framecraft.backends.comfy_custom import ComfyCustomBackend
from framecraft.backends.comfy_local import ComfyLocalBackend
from framecraft.backends.comfy_remote import ComfyRemoteBackend
from framecraft.media import read_image, write_image
from framecraft.pipeline.autopilot import Autopilot

BIND = {"prompt": "6.inputs.text", "seed": "3.inputs.seed", "width": "5.inputs.width", "height": "5.inputs.height"}


def job(**kw):
    return JobSpec(**{"id": "a", "project": "p", "kind": "image", "prompt": "a boat", "seed": 9, "width": 64, "height": 96, **kw})


def custom(**kw):
    return job(params={"workflow": str(ROOT / "examples/comfy_workflows/text_to_image_api.json"), "bind": BIND, "output": "9"}, **kw)


class Comfy(ThreadingHTTPServer):
    """answer: what /prompt does after the run is in the queue: ok, lost, 400, 500, html, partly. old: it ignores the prompt_id of the client."""
    daemon_threads = True

    def __init__(self, png):
        self.png, self.sent, self.queue, self.history, self.asked = png, [], [], {}, []
        self.answer, self.old, self.on_prompt = "ok", False, lambda: None
        super().__init__(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server_port}"

    def finish(self, status="success"):
        for i in self.queue:
            self.history[i] = {"status": {"status_str": status, "messages": []}, "outputs": {n: {"images": [{"filename": "x.png", "type": "output"}]} for n in ("save", "9")}}
        self.queue = []


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, code=200):
        self.send_response(code)
        self.end_headers()
        self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode())

    def do_POST(self):
        s, body = self.server, json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if s.answer == "400":
            return self.reply({"error": "bad node", "node_errors": {}}, 400)
        rid = str(uuid.uuid4()) if s.old else body["prompt_id"]
        s.sent.append(rid)
        s.queue.append(rid)
        s.on_prompt()
        if s.answer == "500":
            self.reply(b"gateway", 502)
        elif s.answer == "html":
            self.reply(b"<html>")
        elif s.answer == "ok":
            self.reply({"prompt_id": rid, "number": 1, "node_errors": {}})
        elif s.answer == "partly":  # as ComfyUI does when one of two outputs is wrong
            self.reply({"prompt_id": rid, "number": 1, "node_errors": {"12": {"errors": [{"message": "Value not in list"}]}}})
        # lost: the line is closed without a word

    def do_GET(self):
        s, path = self.server, self.path.split("?")[0]
        s.asked.append(path)
        if path == "/queue":
            self.reply({"queue_running": [[0, i, {}] for i in s.queue], "queue_pending": []})
        elif path.startswith("/history/"):
            i = path.rpartition("/")[2]
            self.reply({i: s.history[i]} if i in s.history else {})
        elif path == "/object_info":
            self.reply({n: {"output_node": n in ("SaveImage", "PreviewImage")} for n in ("KSampler", "CheckpointLoaderSimple", "EmptyLatentImage", "CLIPTextEncode", "VAEDecode",
                                                                                       "SaveImage", "PreviewImage")})
        else:
            self.reply(s.png)

    def log_message(self, *a):
        pass


@pytest.fixture
def start(tmp_path):
    write_image(tmp_path / "x.png", np.full((96, 64, 3), 90, np.uint8))
    made = []

    def make():
        made.append(Comfy((tmp_path / "x.png").read_bytes()))
        return made[-1]

    yield make
    for s in made:
        s.shutdown()
        s.server_close()


@pytest.fixture
def server(start):
    return start()


def remote(server, out, **kw):
    return ComfyRemoteBackend(out, server.url, "secret-token", allow_loopback=True, **{"poll_s": 0.01, "timeout_s": 0.1, **kw})


def note(out):
    return json.loads((out / "a.comfy.json").read_text(encoding="utf-8"))["requests"]


ENGINES = {"remote": (remote, job), "local": (lambda s, out, **kw: ComfyLocalBackend(out, s.url, **{"poll_s": 0.01, "timeout_s": 0.1, **kw}), job),
           "custom": (lambda s, out, **kw: ComfyCustomBackend(out, s.url, **{"poll_s": 0.01, "timeout_s": 0.1, **kw}), custom)}


@pytest.mark.parametrize("name", ENGINES)
def test_after_a_timeout_the_same_run_is_fetched(server, tmp_path, name):
    make, spec = ENGINES[name]
    with pytest.raises(BackendError, match="timed out"):
        make(server, tmp_path / "o").submit(spec())
    with pytest.raises(BackendError, match="timed out"):  # still in the queue, and its own run does not count as a busy queue
        make(server, tmp_path / "o").submit(spec())
    server.finish()
    r = make(server, tmp_path / "o").resume(spec())
    assert len(server.sent) == 1 and r.metadata["prompt_id"] == server.sent[0] and read_image(r.outputs[0]).shape == (96, 64, 3)
    assert make(server, tmp_path / "o").submit(spec()).status == "succeeded" and len(server.sent) == 1  # a finished result can be fetched again
    server.queue = ["of somebody else"]
    if name != "remote":
        with pytest.raises(BackendError, match="already has 1 jobs"):
            make(server, tmp_path / "o").submit(spec(seed=10))


def test_a_run_that_is_killed_right_after_sending_is_found_again(server, tmp_path):
    code = ("import sys; from framecraft.backends.base import JobSpec; from framecraft.backends.comfy_remote import ComfyRemoteBackend as B\n"
            "B(sys.argv[1], sys.argv[2], allow_loopback=True).submit(JobSpec.model_validate_json(sys.argv[3]))")
    ready = threading.Event()
    p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "o"), server.url, job().model_dump_json()], cwd=ROOT)
    server.on_prompt = lambda: (ready.wait(30), p.kill(), p.wait(30))  # before the answer goes out
    ready.set()
    assert p.wait(60) != 0 and note(tmp_path / "o")[0]["status"] == "submitting"
    server.on_prompt = lambda: None
    server.finish()
    assert remote(server, tmp_path / "o").submit(job()).status == "succeeded" and len(server.sent) == 1


@pytest.mark.parametrize("name", ENGINES)
def test_a_workflow_that_is_refused_in_part_is_in_the_queue_and_not_sent_again(server, tmp_path, name):
    make, spec = ENGINES[name]
    server.answer = "partly"
    with pytest.raises(BackendError, match="refused a part of the workflow.*Value not in list"):
        make(server, tmp_path / "o").submit(spec())
    assert [(r["status"], r["prompt_id"]) for r in note(tmp_path / "o")] == [("submitted", server.sent[0])]
    with pytest.raises(BackendError, match="timed out"):
        make(server, tmp_path / "o").submit(spec())
    server.finish()
    assert make(server, tmp_path / "o").submit(spec()).metadata["prompt_id"] == server.sent[0] and len(server.sent) == 1


def test_after_a_refusal_in_part_no_other_node_is_taken_for_the_result(server, tmp_path):
    def spec(output):
        return job(params={k: v for k, v in (custom().params | {"output": output}).items() if v})

    def go(output):
        return ENGINES["custom"][0](server, tmp_path / "o").submit(spec(output))

    server.answer, server.on_prompt = "partly", server.finish
    with pytest.raises(BackendError, match="name the node of the result in params.output"):
        go("")
    for _ in range(2):
        with pytest.raises(BackendError, match='nobody said which node.*"output": "9"'):
            go("")
    assert not list((tmp_path / "o").rglob("*.png"))
    assert go("9").status == "succeeded" and len(server.sent) == 1  # the same run, now that somebody has decided


@pytest.mark.parametrize("second", ["SaveImage", "PreviewImage", ""])
def test_when_the_answer_is_lost_too_the_result_is_not_guessed(server, tmp_path, second):
    """Node 12 was refused and node 9 ran, but the line was closed before anybody heard of it."""
    graph = json.loads((ROOT / "examples/comfy_workflows/text_to_image_api.json").read_text(encoding="utf-8"))
    if second:
        graph["12"] = {"class_type": second, "inputs": {"images": ["8", 0]}}
    (tmp_path / "w.json").write_text(json.dumps(graph), encoding="utf-8")

    def go(**kw):
        return ENGINES["custom"][0](server, tmp_path / "o").submit(job(params={"workflow": str(tmp_path / "w.json"), "bind": BIND, **kw}))

    def only_node_9():
        server.finish()
        for run in server.history.values():
            run["outputs"].pop("save", None)

    server.answer, server.on_prompt = "lost", only_node_9
    with pytest.raises(BackendError, match="may have arrived all the same"):
        go()
    if second:
        for _ in range(2):
            with pytest.raises(BackendError, match='may have refused a part.*"output": "9"'):
                go()
        assert not list((tmp_path / "o").rglob("*.png"))
    assert go(**({"output": "9"} if second else {})).status == "succeeded" and len(server.sent) == 1  # with one output there is nothing to confuse


@pytest.mark.parametrize("answer", ["lost", "500", "html"])
@pytest.mark.parametrize("old", [False, True])
def test_a_lost_answer_is_never_a_second_run(server, tmp_path, answer, old):
    server.answer, server.old = answer, old
    with pytest.raises(BackendError, match="may have arrived all the same"):
        remote(server, tmp_path / "o").submit(job())
    server.answer = "ok"
    server.finish()
    if not old:
        assert remote(server, tmp_path / "o").submit(job()).metadata["prompt_id"] == server.sent[0] and len(server.sent) == 1
        return
    for _ in range(2):
        with pytest.raises(BackendError, match="neither in its history nor in its queue.*--force-resend a"):
            remote(server, tmp_path / "o").submit(job())
    assert len(server.sent) == 1
    with pytest.raises(BackendError, match="timed out"):
        remote(server, tmp_path / "o", force_resend=["a"]).submit(job())
    server.finish()
    assert remote(server, tmp_path / "o").submit(job()).metadata["prompt_id"] == server.sent[1] and len(server.sent) == 2


def test_an_older_server_gives_its_own_number(server, tmp_path):
    server.old = True
    with pytest.raises(BackendError, match="timed out"):
        remote(server, tmp_path / "o").submit(job())
    assert note(tmp_path / "o")[0]["prompt_id"] == server.sent[0]
    server.finish()
    assert remote(server, tmp_path / "o").resume(job()).status == "succeeded" and len(server.sent) == 1


@pytest.mark.parametrize("change", [{"prompt": "a train"}, {"seed": 10}])
def test_another_request_is_a_new_run_and_the_first_one_stays_on_record(server, tmp_path, change):
    server.on_prompt = server.finish
    for spec in (job(), job(**change), job(), job(**change)):
        remote(server, tmp_path / "o").submit(spec)
    assert len(server.sent) == 2


def test_another_server_is_not_asked_for_the_old_run(start, tmp_path):
    a, b = start(), start()
    b.on_prompt = b.finish
    with pytest.raises(BackendError, match="timed out"):
        remote(a, tmp_path / "o").submit(job())
    remote(b, tmp_path / "o").submit(job())
    assert len(b.sent) == 1 and not any(a.sent[0] in x for x in b.asked)
    a.finish()
    assert remote(a, tmp_path / "o").submit(job()).metadata["prompt_id"] == a.sent[0] and len(a.sent) == 1


def test_what_was_refused_or_failed_may_be_sent_again(server, tmp_path):
    server.answer = "400"
    with pytest.raises(BackendError, match="returned 400"):
        remote(server, tmp_path / "o").submit(job())
    assert note(tmp_path / "o") == []
    server.answer, server.on_prompt = "ok", lambda: server.finish("error")
    with pytest.raises(BackendError, match="failed"):
        remote(server, tmp_path / "o").submit(job())
    server.on_prompt = lambda: None
    with pytest.raises(BackendError, match="timed out"):
        remote(server, tmp_path / "o").submit(job())
    assert len(server.sent) == 2
    server.finish("error")  # it failed while nobody watched
    server.on_prompt = server.finish
    assert remote(server, tmp_path / "o").resume(job()) is None
    assert remote(server, tmp_path / "o").submit(job()).status == "succeeded" and len(server.sent) == 3


def test_a_run_that_fails_while_it_is_waited_for_is_not_sent_again_in_the_same_breath(server, tmp_path):
    with pytest.raises(BackendError, match="timed out"):
        remote(server, tmp_path / "o").submit(job())
    threading.Timer(0.5, server.finish, ["error"]).start()
    with pytest.raises(BackendError, match="failed"):
        remote(server, tmp_path / "o", timeout_s=30).submit(job())
    assert len(server.sent) == 1


def test_a_server_that_is_not_there_leaves_nothing_to_clear_up(server, tmp_path):
    b = ComfyRemoteBackend(tmp_path / "o", "http://127.0.0.1:9", allow_loopback=True)
    with pytest.raises(BackendError, match="unreachable"):
        b.submit(job())
    assert note(tmp_path / "o") == []


def test_a_restarted_server_does_not_stop_a_job_that_was_fetched_once(server, tmp_path):
    server.on_prompt = server.finish
    remote(server, tmp_path / "o").submit(job())
    server.history = {}
    remote(server, tmp_path / "o").submit(job())
    assert len(server.sent) == 2


def test_the_record_is_on_disk_before_the_request_and_holds_no_address_or_token(server, tmp_path):
    seen = []
    server.on_prompt = lambda: (seen.extend(note(tmp_path / "o")), server.finish())
    remote(server, tmp_path / "o").submit(job())
    assert [(r["status"], r["prompt_id"]) for r in seen] == [("submitting", server.sent[0])]
    text = (tmp_path / "o/a.comfy.json").read_text(encoding="utf-8")
    assert "secret-token" not in text and "127.0.0.1" not in text and str(server.server_port) not in text and "boat" not in text
    (tmp_path / "o/a.comfy.json").write_text("{", encoding="utf-8")
    with pytest.raises(BackendError, match="damaged"):
        remote(server, tmp_path / "o").submit(job())
    assert len(server.sent) == 1


def test_force_resend_reaches_the_engine_from_both_command_lines(server, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FRAMECRAFT_COMFY_LOCAL_URL", server.url)
    server.on_prompt = server.finish
    (tmp_path / "job.json").write_text(job().model_dump_json(), encoding="utf-8")
    for args in ([], [], ["--force-resend", "b"]):
        assert cli.main(["submit", "comfy_local", str(tmp_path / "job.json"), "--out", str(tmp_path / "o"), *args]) == 0
    assert len(server.sent) == 1
    assert cli.main(["submit", "comfy_local", str(tmp_path / "job.json"), "--out", str(tmp_path / "o"), "--force-resend", "a"]) == 0
    assert len(server.sent) == 2


def test_autopilot_fetches_instead_of_sending_again(server, tmp_path, monkeypatch, frame_files):
    monkeypatch.setenv("FRAMECRAFT_COMFY_LOCAL_URL", server.url)
    monkeypatch.setattr(ComfyLocalBackend.__init__, "__kwdefaults__", {**ComfyLocalBackend.__init__.__kwdefaults__, "timeout_s": 0.1, "poll_s": 0.01})
    monkeypatch.setattr(ComfyLocalBackend, "_upload", lambda *a: None)
    shot = {"picture": "p", "cause": "c", "seconds": 1.5, "kind": "video", "engine": "comfy_local", "start": str(frame_files[0])}
    fx = {"picture": "p", "cause": "c", "seconds": 1, "params": {"effect": "ribbons"}}
    b = brief(width=720, height=1280, shots=[shot, fx], assets=[{"asset_id": "shot-02-start", "commercial_use": "allowed"}])

    def waiting(**kw):
        r = Autopilot(b, tmp_path / "o", submit=True, **kw).run()
        assert r["stages"][-1]["name"] == "shots", r["stages"][-1]["detail"]
        return r["stages"][-1]["waiting"]["shot-02"]

    assert "timed out" in waiting() and "timed out" in waiting() and len(server.sent) == 1
    server.queue = []
    assert "--force-resend shot-02" in waiting() and len(server.sent) == 1
    assert "timed out" in waiting(paid={"force_resend": ("shot-02",)}) and len(server.sent) == 2
