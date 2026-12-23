import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg

import framecraft
from framecraft.audio.words import Words, estimate_words
from framecraft.mcp_server import TOOLS, Server
from framecraft.media import run, tool
from framecraft.sources.base import SOURCES

NAMES = {"framecraft_doctor", "framecraft_plan_brief", "framecraft_assemble", "framecraft_audit_qa", "framecraft_export_subtitles", "framecraft_prepare_publish_pack"}


@pytest.fixture
def server(tmp_path):
    (tmp_path / "root").mkdir()
    return Server(tmp_path / "root")


def ask(server, method, params=None, rid=1):
    return server.handle({"jsonrpc": "2.0", "id": rid, "method": method, **({} if params is None else {"params": params})})


def call(server, name, **arguments):
    return ask(server, "tools/call", {"name": name, "arguments": arguments})


def good(answer):
    assert "error" not in answer, answer
    r = answer["result"]
    assert not r["isError"], r["structuredContent"]
    assert json.loads(r["content"][0]["text"]) == json.loads(json.dumps(r["structuredContent"], allow_nan=False))
    return r["structuredContent"]


def refused(answer, code, error_code):
    assert (answer["error"]["code"], answer["error"]["data"]["error_code"]) == (code, error_code), answer
    return answer["error"]["message"]


def put(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def film(server, make_video):
    """A clip with sound, copied into the root."""
    out = server.work.root / "clip.mp4"
    out.write_bytes(make_video(moving(96, 540, 960), audio="sine=frequency=440").read_bytes())
    return out


# ---------- protocol ----------
def test_handshake():
    s = Server(ROOT)
    r = ask(s, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})["result"]
    assert r["protocolVersion"] == "2025-06-18" and r["capabilities"] == {"tools": {}} and r["serverInfo"]["version"] == framecraft.__version__
    assert ask(s, "initialize", {"protocolVersion": "2099-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    refused(ask(s, "initialize", {}), -32602, "INVALID_ARGUMENT")
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert ask(s, "ping", rid="a") == {"jsonrpc": "2.0", "id": "a", "result": {}}


def test_exactly_six_tools_and_none_can_publish(server):
    tools = ask(server, "tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == NAMES and len(tools) == 6
    for t in tools:
        assert t["inputSchema"]["type"] == "object" and t["inputSchema"]["additionalProperties"] is False and t["description"]
        assert not {"approve_publish", "submit", "force_republish", "confirm_rights", "dry_run", "token"} & set(t["inputSchema"].get("properties", {}))
    refused(call(server, "framecraft_publish"), -32602, "UNKNOWN_TOOL")
    refused(call(server, "framecraft_prepare_publish_pack", video="a", meta="b", out="c", approve_publish=True), -32602, "INVALID_ARGUMENT")


@pytest.mark.parametrize("msg, code", [
    ([], -32600), ("x", -32600), ({"id": 1, "method": "ping"}, -32600), ({"jsonrpc": "2.0", "id": None, "method": "ping"}, -32600),
    ({"jsonrpc": "2.0", "id": True, "method": "ping"}, -32600),
    ({"jsonrpc": "2.0", "id": 1}, -32600), ({"jsonrpc": "2.0", "id": 1, "method": "server/discover"}, -32601),
    ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}, -32602)])
def test_bad_messages_have_the_standard_codes(server, msg, code):
    assert server.handle(msg)["error"]["code"] == code


def test_one_answer_per_line_and_a_bad_line_does_not_end_the_server(server):
    lines = [b"{oops\n", b"\n", b"\xff\xfe\n", b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n', b'{"jsonrpc":"2.0","id":9,"result":{}}\n',
             b'[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"x"}]\n', b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n']
    out = io.BytesIO()
    server.serve(lines, out)
    got = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [g["error"]["code"] for g in got[:2]] == [-32700, -32700] and got[2] == [{"jsonrpc": "2.0", "id": 1, "result": {}}] and got[3]["id"] == 2 and len(got) == 4


@needs_ffmpeg
def test_real_process_over_stdio(tmp_path):
    asked = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}, {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "framecraft_plan_brief", "arguments": {"template": "光", "out": "plan"}}}]
    p = subprocess.run([sys.executable, "-m", "framecraft", "mcp", "--root", str(tmp_path)], input="".join(json.dumps(m) + "\n" for m in asked).encode(), capture_output=True,
                       timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)})
    got = [json.loads(x) for x in p.stdout.decode("utf-8").splitlines()]
    assert p.returncode == 0 and [g["id"] for g in got] == [1, 2, 3] and got[2]["result"]["structuredContent"]["status"] == "HOLD"
    assert (tmp_path / "plan/brief.json").is_file()


# ---------- sandbox ----------
@pytest.mark.parametrize("name", ["../secret.json", "a/../../secret.json", "ABSOLUTE"])
def test_paths_outside_the_root_are_refused(server, tmp_path, name):
    secret = put(tmp_path / "secret.json", {})
    name = str(secret) if name == "ABSOLUTE" else name
    for tool_name, args in (("framecraft_plan_brief", {"brief": name, "out": "o"}), ("framecraft_plan_brief", {"template": "x", "out": name}),
                            ("framecraft_assemble", {"timeline": name, "out": "o"}),
                            ("framecraft_assemble", {"demo": True, "out": name}), ("framecraft_audit_qa", {"video": name}),
                            ("framecraft_export_subtitles", {"words": name, "out": "o"}),
                            ("framecraft_prepare_publish_pack", {"video": name, "meta": "m", "out": "o"})):
        assert "outside the root" in refused(call(server, tool_name, **args), -32010, "PATH_OUTSIDE_ROOT")
    assert not list(server.work.root.iterdir()) and secret.read_text() == "{}"


def test_a_link_out_of_the_root_is_refused(server, tmp_path):
    outside, link = tmp_path / "outside", server.work.root / "link"
    outside.mkdir()
    put(outside / "words.json", {})
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:  # Windows without the right to make links: a junction needs none
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True)
    refused(call(server, "framecraft_export_subtitles", words="link/words.json", out="o"), -32010, "PATH_OUTSIDE_ROOT")
    refused(call(server, "framecraft_plan_brief", template="x", out="link/new"), -32010, "PATH_OUTSIDE_ROOT")
    assert [p.name for p in outside.iterdir()] == ["words.json"]


def test_paths_inside_files_are_checked_too(server, tmp_path):
    root = server.work.root
    (tmp_path / "x.mp4").write_bytes(b"x")
    put(root / "t.json", {"total_frames": 2, "cuts": [{"id": "a", "first": 0, "last": 1, "source": "../x.mp4"}]})
    refused(call(server, "framecraft_assemble", timeline="t.json", out="o"), -32010, "PATH_OUTSIDE_ROOT")
    brief = json.loads((ROOT / "framecraft/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    for change in ({"audio": "../x.mp4"}, {"suite": "../x.yaml"}, {"shots": [{"picture": "a", "cause": "b", "seconds": 2, "params": {"subject": {"glb": "../x.glb"}}}]},
                   {"shots": [{"picture": "a", "cause": "b", "seconds": 2, "source": str(tmp_path / "x.mp4")}]}):
        put(root / "b.json", brief | change)
        refused(call(server, "framecraft_plan_brief", brief="b.json", out="o"), -32010, "PATH_OUTSIDE_ROOT")
    assert not (root / "o").exists()


def test_a_playlist_is_not_a_video(server, tmp_path):
    (server.work.root / "list.mp4").write_text(f"#EXTM3U\n#EXTINF:1,\n{(tmp_path / 'x.ts').as_posix()}\n", encoding="utf-8")
    r = call(server, "framecraft_audit_qa", video="list.mp4")["result"]
    assert r["isError"] and r["structuredContent"]["error_code"] == "TOOL_FAILED" and "not a video" in r["structuredContent"]["message"]


def test_nothing_is_overwritten(server):
    (server.work.root / "full").mkdir()
    keep = put(server.work.root / "full/brief.json", {"mine": 1})
    r = call(server, "framecraft_plan_brief", template="x", out="full")["result"]
    assert r["isError"] and "not empty" in r["content"][0]["text"] and json.loads(keep.read_text()) == {"mine": 1}


@pytest.mark.parametrize("name, args", [("framecraft_doctor", {"x": 1}), ("framecraft_plan_brief", {"out": "o"}),
                                        ("framecraft_plan_brief", {"brief": "a", "template": "b", "out": "o"}),
                                        ("framecraft_assemble", {"out": "o"}), ("framecraft_assemble", {"demo": True, "words": "w", "out": "o"}), ("framecraft_audit_qa", {}),
                                        ("framecraft_audit_qa", {"video": 3}), ("framecraft_audit_qa", {"video": "a\0b"}),
                                        ("framecraft_export_subtitles", {"words": "w", "out": "o", "width": "wide"}),
                                        ("framecraft_audit_qa", [1])])
def test_bad_arguments_have_a_code(server, name, args):
    refused(ask(server, "tools/call", {"name": name, "arguments": args}), -32602, "INVALID_ARGUMENT")


# ---------- the tools at work ----------
def test_doctor(server):
    r = good(call(server, "framecraft_doctor"))
    assert {"python", "ffmpeg", "plugins"} <= {c["check"] for c in r["checks"]} | {"plugins"}


@needs_ffmpeg
def test_plan_brief(server, monkeypatch):
    monkeypatch.setattr("framecraft.pipeline.autopilot.synthesize", lambda *a, **k: pytest.fail("a plan must not start a speech program"))
    r = good(call(server, "framecraft_plan_brief", template="How rivers bend", out="plan"))
    assert r["status"] == "HOLD" and r["files"] == ["plan/brief.json", "plan/storyboard.json"] and "sample material" in r["note"]
    brief = json.loads((server.work.root / "plan/brief.json").read_text(encoding="utf-8"))
    brief["shots"][0] |= {"stock_query": "river", "params": {}}  # conftest fails the test if this searches
    brief["voiceover"] = {"segments": [{"id": "v", "shot_id": brief["shots"][0]["id"], "text": "Water turns.", "provider": "silent"}]}
    put(server.work.root / "mine.json", brief)
    assert good(call(server, "framecraft_plan_brief", brief="mine.json", out="again"))["status"] == "HOLD"
    monkeypatch.setitem(SOURCES, "clips", lambda: pytest.fail("a plan must not start a source plugin"))
    del brief["shots"][0]["stock_query"]
    brief["shots"][0]["fetch"] = {"plugin": "clips", "ref": "x"}
    put(server.work.root / "fetch.json", brief)
    assert good(call(server, "framecraft_plan_brief", brief="fetch.json", out="fetched"))["status"] == "HOLD"
    put(server.work.root / "bad.json", {k: v for k, v in brief.items() if k != "voiceover"} | {"shots": [brief["shots"][1] | {"engine": "flow", "kind": "video", "params": {}}]})
    r = good(call(server, "framecraft_plan_brief", brief="bad.json", out="third"))
    assert r["status"] == "FAIL" and r["stages"][-1]["detail"]


@needs_ffmpeg
def test_assemble_then_audit_and_subtitles(server, film):
    root = server.work.root
    words = Words(timing_source="script_estimated", words=tuple(estimate_words("Look at this", "a", 0.1, 1.8)))
    put(root / "words.json", words.model_dump(mode="json"))
    put(root / "t.json", {"width": 540, "height": 960, "total_frames": 96, "audio": "clip.mp4", "cuts": [{"id": "a", "first": 0, "last": 95, "source": "clip.mp4"}],
                          "cards": [{"text": "Up here", "first": 0, "last": 47, "position": "top", "backing": "edge_band"}]})
    r = good(call(server, "framecraft_assemble", timeline="t.json", words="words.json", out="film"))
    assert r["film"] == "film/film.mp4" and r["frames"] == 96 and [c["style"] for c in r["cards"]] == ["edge_band"] * 2
    r = good(call(server, "framecraft_audit_qa", video=r["film"], timeline=r["timeline"], min_shots=1))
    assert r["structure"]["contrast"]["top"] >= 4.5 and r["structure"]["contrast"]["karaoke_highlight"] >= 4.5 and r["technical"]["frozen_background"] == []
    assert abs(r["length"]["sound_s"] - r["length"]["picture_s"]) < 0.1 and not [f for f in r["fails"] if "sound lasts" in f]
    r = good(call(server, "framecraft_export_subtitles", words="words.json", out="subs", width=540, height=960))
    assert r["files"] == ["subs/words.ass", "subs/words.srt"] and "Look at this" in (root / "subs/words.srt").read_text(encoding="utf-8")


@needs_ffmpeg
def test_audit_finds_defects(server, make_video):
    root = server.work.root
    still = np.full((960, 540, 3), 90, np.uint8)
    (root / "still.mp4").write_bytes(make_video([still] * 48, audio="anullsrc").read_bytes())
    r = good(call(server, "framecraft_audit_qa", video="still.mp4"))
    assert r["verdict"] == "FAIL" and any("static" in f for f in r["fails"]) and r["technical"]["loudness"]["true_peak"] is None  # -inf is not JSON
    run([tool("ffmpeg"), "-v", "error", "-i", str(root / "still.mp4"), "-t", "1", "-c:v", "copy", "-an", str(root / "v.mp4")])
    run([tool("ffmpeg"), "-v", "error", "-i", str(root / "v.mp4"), "-f", "lavfi", "-t", "2", "-i", "sine", "-c:v", "copy", "-c:a", "aac", str(root / "long.mp4")])
    assert any("the sound lasts" in f for f in good(call(server, "framecraft_audit_qa", video="long.mp4"))["fails"])


@needs_ffmpeg
def test_publish_pack_is_always_a_dry_run(server, film, monkeypatch):
    from framecraft.media import sha256_file
    from framecraft.publish import base
    monkeypatch.setattr(base, "https", lambda *a, **k: pytest.fail("the network was used"))
    for e in ("FRAMECRAFT_TIKTOK_TOKEN", "FRAMECRAFT_X_TOKEN", "FRAMECRAFT_YOUTUBE_TOKEN"):
        monkeypatch.setenv(e, "a-token")
    root = server.work.root
    put(root / "meta.json", {"title": "A clip", "privacy": "public"})
    r = good(call(server, "framecraft_prepare_publish_pack", video="clip.mp4", meta="meta.json", out="one"))
    assert r["status"] == "HOLD" and r["sent"] is False and r["rights"]["verdict"] == "MISSING"
    assert len(r["platforms"]) == 6 and {p["status"] for p in r["platforms"]} == {"dry_run"} and "one/manifest.json" in r["files"]
    asset = {"asset_id": "film-A", "sha256": sha256_file(film), "role": "film", "origin": "assembled", "provider": "framecraft"}
    for use, verdict, status in (("unknown", "BLOCKED", "FAIL"), ("allowed", "CLEARED", "HOLD")):
        put(root / "provenance.json", {"assets": [asset | {"commercial_use": use}]})
        r = good(call(server, "framecraft_prepare_publish_pack", video="clip.mp4", meta="meta.json", platforms=["tiktok"], out=use))
        assert (r["rights"]["verdict"], r["status"], r["sent"]) == (verdict, status, False)
    refused(call(server, "framecraft_prepare_publish_pack", video="clip.mp4", meta="meta.json", platforms=["myspace"], out="z"), -32602, "INVALID_ARGUMENT")


@needs_ffmpeg
def test_demo_film(server):
    r = good(call(server, "framecraft_assemble", demo=True, out="demo"))
    assert r["status"] == "HOLD" and (server.work.root / r["film"]).stat().st_size and "demo/provenance.json" in r["files"]


def test_tools_match_the_readme():
    for name in ("README.md", "README.zh-TW.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert set(TOOLS) == NAMES and all(f"`{n}`" in text for n in NAMES) and '"mcpServers"' in text
