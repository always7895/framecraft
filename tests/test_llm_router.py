import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from framecraft.backends import local_llm_router as lr
from framecraft.backends.base import BackendError

DEAD = lr.Route(name="dead", url="http://127.0.0.1:9/v1")


@pytest.fixture
def server():
    """OpenAI-compatible stub. state["answer"] is the message text."""
    state = {"answer": "{}", "seen": [], "auth": []}

    class H(BaseHTTPRequestHandler):
        def send(self, obj):
            state["auth"].append(self.headers.get("Authorization"))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_GET(self):
            self.send({"data": [{"id": "tiny"}]} if self.path == "/v1/models" else {})

        def do_POST(self):
            state["seen"].append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.send({"choices": [{"message": {"content": state["answer"]}}]})

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    state["route"] = lr.Route(name="live", url=f"http://127.0.0.1:{s.server_port}/v1")
    yield state
    s.shutdown()
    s.server_close()


def test_falls_over_to_a_live_server(server):
    server["answer"] = '<think>hm</think>```json\n{"reason": "slow", "choice": "cut"}\n```'
    router = lr.LocalLLMRouter([DEAD, server["route"]])
    assert router.decide("Cut or hold?", ["cut", "hold"], context="shot 3") == lr.Decision(choice="cut", reason="slow", route="live")
    body = server["seen"][0]
    assert body["model"] == "tiny" and body["response_format"]["json_schema"]["schema"]["properties"]["choice"]["enum"] == ["cut", "hold"]
    s = router.status()
    assert (s["dead"]["up"], s["live"]) == (False, {"up": True, "models": ["tiny"]})


@pytest.mark.parametrize("answer", ["", "cut", '{"choice": "maybe", "reason": ""}', "[]", '"cut"', "null"])
def test_bad_answers_are_refused(server, answer):
    server["answer"] = answer
    with pytest.raises(BackendError, match="out of format"):
        lr.LocalLLMRouter([server["route"]]).decide("?", ["cut", "hold"])


def test_model_can_add_doubt_but_never_clear_a_rule(server):
    router = lr.LocalLLMRouter([server["route"]])
    server["answer"] = '{"choice": "no", "reason": "fine"}'
    assert router.precheck("保證獲利")["verdict"] == "BLOCK"
    assert router.precheck("最後3組")["verdict"] == "REVIEW"
    assert router.precheck("陶瓷杯")["verdict"] == "CLEAR"
    server["answer"] = '{"choice": "yes", "reason": "vague"}'
    assert router.precheck("陶瓷杯")["verdict"] == "REVIEW"
    offline = lr.LocalLLMRouter([DEAD]).precheck("陶瓷杯")
    assert offline["verdict"] == "REVIEW" and offline["model"]["choice"] == "unavailable"


def test_draft_shots(server):
    router, shot = lr.LocalLLMRouter([server["route"]]), {"picture": "rain on glass", "cause": "wind", "seconds": 2}
    server["answer"] = json.dumps({"shots": [shot, shot]})
    shots, route = router.draft_shots("a quiet morning", 2)
    assert len(shots) == 2 and shots[0].cause == "wind" and route == "live"
    with pytest.raises(BackendError):
        router.draft_shots("a quiet morning", 3)


def test_images_need_a_vision_route(server, frame_files, monkeypatch):
    server["answer"] = '{"choice": "yes", "reason": ""}'
    with pytest.raises(BackendError, match="vision"):
        lr.LocalLLMRouter([server["route"]]).decide("Is it dark?", ["yes", "no"], images=frame_files[:1])
    monkeypatch.setenv("MY_KEY", "abc")
    route = server["route"].model_copy(update={"vision": True, "key_env": "MY_KEY"})
    lr.LocalLLMRouter([route]).decide("Is it dark?", ["yes", "no"], images=frame_files[:1])
    assert server["seen"][-1]["messages"][-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    assert server["auth"][-1] == "Bearer abc"


def test_routes_config(tmp_path, monkeypatch):
    with pytest.raises(BackendError, match="https"):
        lr.LocalLLMRouter([lr.Route(name="lan", url="http://gpu.example.com/v1")])
    f = tmp_path / "r.json"
    f.write_text('[{"name": "x", "url": "http://localhost:1/v1", "model": "m"}]', encoding="utf-8")
    monkeypatch.setenv("FRAMECRAFT_LLM_ROUTES", str(f))
    assert lr.LocalLLMRouter().routes[0].model == "m"
