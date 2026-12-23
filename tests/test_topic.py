"""autopilot --topic against a stand-in for an OpenAI-compatible server on this machine."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import needs_ffmpeg
from test_assembler import needs_font

from framecraft import cli
from framecraft.planner import topic
from framecraft.planner.topic import TopicError, parse_json, plan_topic


def shot(seconds=1.5, effect="caustics", **kw):
    return {"picture": "Water runs between stones", "cause": "Gravity pulls it down", "seconds": seconds, "card": "Outside is faster",
            "look": {"effect": effect, "speed": 2}, **kw}


def plan(**kw):
    return {"title": "How rivers bend", "description": "Why a river is never straight.", "tags": ["river"], "language": "en",
            "hooks": [shot(2, "nebula", card="Rivers never run straight"), shot(1.5, "nebula", card="Why do rivers bend?")],
            "shots": [shot(1), shot(1.75, "ribbons", card="It cuts the outer bank"), shot(1.25, "network", card="The bend grows")], **kw}


@pytest.fixture
def llm(monkeypatch):
    """state["answers"]: message texts, used up one by one; the last one stays."""
    state = {"answers": [json.dumps(plan())], "seen": [], "auth": [], "status": 200, "raw": None}

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            state["seen"].append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            state["auth"].append(self.headers.get("Authorization"))
            a = state["answers"]
            text = a.pop(0) if len(a) > 1 else a[0]
            self.send_response(state["status"])
            self.end_headers()
            self.wfile.write(state["raw"] or json.dumps({"choices": [{"message": {"content": text}}]}).encode())

        def log_message(self, *a):
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    monkeypatch.setenv("FRAMECRAFT_LLM_BASE_URL", f"http://127.0.0.1:{s.server_port}/v1")
    monkeypatch.setenv("FRAMECRAFT_LLM_MODEL", "tiny")
    for e in ("FRAMECRAFT_TTS_COMMAND", "FRAMECRAFT_KOKORO_PYTHON"):
        monkeypatch.delenv(e, raising=False)
    yield state
    s.shutdown()
    s.server_close()


@needs_ffmpeg
@needs_font
def test_a_topic_becomes_a_film_with_the_texts_of_the_model(llm, tmp_path, capsys):
    out = tmp_path / "o"
    assert cli.main(["autopilot", "--topic", "How rivers bend", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "A language model wrote this plan" in text and "no PEXELS_API_KEY" in text
    b, r = (json.loads((out / f).read_text(encoding="utf-8")) for f in ("brief.json", "report.json"))
    assert r["status"] == "HOLD" and (out / "film_A.mp4").is_file() and [s["card"] for s in b["shots"]] == ["Outside is faster", "It cuts the outer bank", "The bend grows"]
    assert b["id"].startswith("topic-") and b["meta"]["made_with_ai"] is True and b["hooks"][0]["seconds"] == b["hooks"][1]["seconds"] == 2
    path, body = llm["seen"][0]
    assert path == "/v1/chat/completions" and set(body) == {"model", "messages", "stream"} and "How rivers bend" in body["messages"][1]["content"] and llm["auth"] == [None]
    with pytest.raises(SystemExit):  # a second plan would throw away the first one, and paid clips with it
        cli.main(["autopilot", "--topic", "How rivers bend", "--out", str(out)])
    assert len(llm["seen"]) == 1


@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "```\n{}\n```", "<think>maybe {{a}}?</think>\n{}", "Here is the plan:\n```json\n{}\n```\nEnjoy {{it}}!"])
def test_fences_thoughts_and_chatter_are_ignored(llm, wrap):
    llm["answers"] = [wrap.format(json.dumps(plan()))]
    assert plan_topic("rivers")[0].meta.title == "How rivers bend" and len(llm["seen"]) == 1


def test_the_model_gets_one_chance_to_correct_itself(llm):
    llm["answers"] = ["{broken", json.dumps(plan())]
    assert plan_topic("rivers")[0].meta.title == "How rivers bend"
    again = llm["seen"][1][1]["messages"]
    assert again[2] == {"role": "assistant", "content": "{broken"} and "cannot be used" in again[3]["content"]


BAD_COLOUR, LONG = shot(), [shot(12)] * 6
BAD_COLOUR["look"] = {"effect": "caustics", "dark": "blue"}


@pytest.mark.parametrize("answer, code, word", [
    ("", "LLM_BAD_JSON", "no JSON object"), ("I cannot do that.", "LLM_BAD_JSON", "no JSON object"), ('{"title": "cut off', "LLM_BAD_JSON", "after 2 answers"),
    ("[1, 2]", "LLM_BAD_JSON", "no JSON object"), ("{}", "LLM_BAD_PLAN", "shots: Field required"), (json.dumps({**plan(), "shots": [shot()]}), "LLM_BAD_PLAN", "at least 2"),
    (json.dumps({**plan(), "shots": [{"picture": "x"}] * 2}), "LLM_BAD_PLAN", "shots.0.cause"),
    (json.dumps({**plan(), "shots": [shot(), BAD_COLOUR]}), "LLM_BAD_PLAN", "look.dark"),
    (json.dumps({**plan(), "shots": LONG}), "LLM_BAD_PLAN", "limit is 60 s")])
def test_unusable_answers_have_a_code_and_make_no_film(llm, tmp_path, capsys, answer, code, word):
    llm["answers"] = [answer]
    assert cli.main(["autopilot", "--topic", "rivers", "--out", str(tmp_path / "o")]) == 1
    err = capsys.readouterr().err
    assert code in err and word in err and len(llm["seen"]) == 2 and not (tmp_path / "o").exists()


def test_the_plan_cannot_reach_files_rights_or_publishing(llm):
    llm["answers"] = [json.dumps({**plan(), "assets": [{"asset_id": "x", "commercial_use": "allowed"}], "audio": "secret.wav", "platforms": ["tiktok"],
                                  "shots": [shot(source="secret.mp4", engine="flow", params={"workflow": "x"}), shot()]})]
    b, _ = plan_topic("rivers")
    assert b.audio is None and b.assets == () and b.platforms == ("all",) and b.shots[0].source is None and b.shots[0].engine == "auto" and set(b.shots[0].params) >= {"effect"}


def test_missing_settings_are_named_and_no_sample_is_passed_off(monkeypatch, tmp_path, capsys):
    assert cli.main(["autopilot", "--topic", "rivers", "--out", str(tmp_path / "o")]) == 1
    err = capsys.readouterr().err
    assert "LLM_NOT_CONFIGURED" in err and "FRAMECRAFT_LLM_BASE_URL, FRAMECRAFT_LLM_MODEL" in err and not (tmp_path / "o").exists()
    monkeypatch.setenv("FRAMECRAFT_LLM_MODEL", "m")
    for url, word in (("https://llm.example.com/v1", "FRAMECRAFT_LLM_API_KEY"), ("http://llm.example.com/v1", "https")):
        monkeypatch.setenv("FRAMECRAFT_LLM_BASE_URL", url)
        with pytest.raises(TopicError, match=word) as e:
            plan_topic("rivers")
        assert e.value.code == "LLM_NOT_CONFIGURED"
        monkeypatch.setenv("FRAMECRAFT_LLM_API_KEY", "abc")


def test_server_errors_do_not_show_the_key(llm, monkeypatch):
    monkeypatch.setenv("FRAMECRAFT_LLM_API_KEY", "k3y-of-the-test")
    llm |= {"status": 401, "raw": b"wrong key k3y-of-the-test"}
    with pytest.raises(TopicError, match="LLM_REQUEST_FAILED.*401") as e:
        plan_topic("rivers")
    assert "k3y" not in str(e.value) and llm["auth"] == ["Bearer k3y-of-the-test"]
    for raw in (b"{}", b"[]", b'{"choices": []}', b"<html>"):
        llm |= {"status": 200, "raw": raw}
        with pytest.raises(TopicError, match="LLM_REQUEST_FAILED"):
            plan_topic("rivers")


def test_stock_and_narration_are_used_only_when_they_are_set_up(llm, monkeypatch):
    text = "The water outside the bend runs faster and takes the bank with it, year after year."
    llm["answers"] = [json.dumps({**plan(), "shots": [shot(1, stock_query="river bend", narration=text), shot()]})]
    b, notes = plan_topic("rivers")
    assert b.voiceover is None and b.shots[0].stock_query == "" and b.shots[0].params["effect"] == "caustics" and len(notes) == 2
    monkeypatch.setenv("PEXELS_API_KEY", "x")
    monkeypatch.setattr(topic, "_voice", lambda language: "af_heart")
    b, notes = plan_topic("rivers")
    s = b.voiceover.segments[0]
    assert notes == [] and b.shots[0].stock_query == "river bend" and b.shots[0].params == {} and (s.shot_id, s.text, s.voice) == ("shot-02", text, "af_heart")
    assert b.shots[0].seconds > 3 and {x.card_position for x in b.shots} == {"top"}  # room for the voice, and for the captions


def test_the_voice_fits_the_language(monkeypatch, tmp_path):
    assert topic._voice("en") is None
    python = tmp_path / "python"
    python.write_bytes(b"")
    monkeypatch.setenv("FRAMECRAFT_KOKORO_PYTHON", str(python))
    monkeypatch.delenv("FRAMECRAFT_TTS_COMMAND", raising=False)
    assert (topic._voice("en-US"), topic._voice("zh-Hant"), topic._voice("fi")) == ("af_heart", "zf_xiaobei", None)


def test_parse_json_reads_the_first_object():
    assert parse_json('x {"a": {"b": 1}} {"c": 2}') == {"a": {"b": 1}}
