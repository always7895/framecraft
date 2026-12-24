"""The web page: who may talk to it, what it serves, and that nothing in it can publish or send a paid shot."""
import hashlib
import http.client
import json
import os
import re
import shutil
import socket
import sys
import threading
import time

import pytest
from conftest import ROOT, moving, needs_ffmpeg
from test_assembler import needs_font

from framecraft import cli
from framecraft.pipeline.autopilot import DEMO
from framecraft.studio import server as studio
from framecraft.studio.server import ACTIONS, Server, byte_range, command

EVIL = '<img src=x onerror="document.title=1">'


@pytest.fixture
def root(tmp_path):
    p = tmp_path / "root" / "影片"
    p.mkdir(parents=True)
    shutil.copyfile(DEMO, p / "brief.json")
    (p / "film_A.mp4").write_bytes(bytes(range(256)) * 1000)
    (p / "secret.txt").write_text("s", encoding="utf-8")
    (tmp_path / "root" / "no project").mkdir()
    (tmp_path / "outside").mkdir()
    shutil.copyfile(DEMO, tmp_path / "outside" / "brief.json")
    return p.parent


def sha(folder):
    return hashlib.sha256((folder / "brief.json").read_bytes()).hexdigest()


@pytest.fixture
def web(root):
    s = Server(root)
    threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ask(web, method, path, body=None, raw=False, **headers):
    c = http.client.HTTPConnection("127.0.0.1", web.server_address[1], timeout=20)
    own = {"Host": web.address, "Origin": f"http://{web.address}", "X-FrameCraft-Token": web.studio.token, "Content-Type": "application/json"}
    own |= {k.replace("_", "-"): v for k, v in headers.items()}
    c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
    if method == "POST" and "Content-Length" not in own:
        own["Content-Length"] = str(len(data))
    for k, v in own.items():
        if v is not None:
            c.putheader(k, v)
    c.endheaders(data)
    r = c.getresponse()
    got = r.read()
    c.close()
    return (r.status, dict(r.headers), got) if raw else (r.status, json.loads(got))


def media(web, file="film_A.mp4", project="影片", token=None, method="GET", **headers):
    from urllib.parse import urlencode
    q = urlencode({"project": project, "file": file, "token": web.studio.media_token if token is None else token})
    return ask(web, method, f"/media?{q}", raw=True, Origin=None, X_FrameCraft_Token=None, **headers)


# ---------- who may talk to it ----------
def test_only_this_machine_is_served(web, root):
    assert web.server_address[0] == "127.0.0.1" and web.socket.getsockname()[0] == "127.0.0.1"
    for args in (["--host", "0.0.0.0"], ["--bind", "0.0.0.0"]):
        with pytest.raises(SystemExit):
            cli.main(["studio", "--root", str(root), *args])
    assert "0.0.0.0" not in (ROOT / "framecraft/studio/server.py").read_text(encoding="utf-8")
    assert cli.main(["studio", "--root", str(root / "none")]) == 1


@pytest.mark.parametrize("host", ["evil.example", "localhost", "127.0.0.1", "127.0.0.1:1", "0.0.0.0", "", None])
def test_another_host_name_is_refused_everywhere(web, host):
    port = web.server_address[1]
    for h in {host, f"{host}:{port}" if host in ("evil.example", "localhost", "0.0.0.0") else host}:
        for method, path in (("GET", "/"), ("GET", "/api/projects"), ("GET", "/media"), ("POST", "/api/run")):
            assert ask(web, method, path, {} if method == "POST" else None, Host=h)[0] == 403


def test_every_action_needs_the_origin_and_the_token(web):
    other = "http://evil.example"
    for path in ACTIONS:
        for bad in ({"Origin": None}, {"Origin": other}, {"Origin": "null"}, {"Origin": f"http://localhost:{web.server_address[1]}"}, {"Origin": f"https://{web.address}"},
                    {"X_FrameCraft_Token": None}, {"X_FrameCraft_Token": "x"}, {"X_FrameCraft_Token": web.studio.media_token}, {"X_FrameCraft_Token": "ü"}):
            assert ask(web, "POST", path, {"project": "影片", "action": "film"}, **bad)[0] == 403, bad
    assert web.studio.runner.rows() == []
    for path in ("/api/projects", "/api/project?name=x", "/api/jobs"):
        assert ask(web, "GET", path, X_FrameCraft_Token=None)[0] == 403
        assert ask(web, "GET", f"{path}{'&' if '?' in path else '?'}token={web.studio.token}", X_FrameCraft_Token=None)[0] == 403  # never from an address
    assert media(web, token="")[0] == media(web, token=web.studio.token)[0] == 403


def test_every_start_has_another_token(web, root):
    s = Server(root)
    assert s.studio.token != web.studio.token and len(s.studio.token) >= 40 and s.link == f"http://{s.address}/#token={s.studio.token}"
    s.server_close()


def test_headers_and_page(web):
    for path in ("/", "/app.js", "/style.css", "/nothing", "/api/projects"):
        _, h, _ = ask(web, "GET", path, raw=True)
        policy = h["Content-Security-Policy"]
        assert policy.startswith("default-src 'self';") and "unsafe" not in policy and "frame-ancestors 'none'" in policy
        assert (h["X-Content-Type-Options"], h["Referrer-Policy"], h["Cross-Origin-Resource-Policy"]) == ("nosniff", "no-referrer", "same-origin")
        assert "Access-Control-Allow-Origin" not in h
    folder = ROOT / "framecraft/studio"
    page, script = (folder / "index.html").read_text(encoding="utf-8"), (folder / "app.js").read_text(encoding="utf-8")
    assert not re.search(r"<script>|<style|\son\w+=|style=|https?://", page)
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|new Function|localStorage|sessionStorage|https?://", script)
    assert script.index("history.replaceState") < script.index("fetch(")
    assert ask(web, "OPTIONS", "/api/run", raw=True)[0] == 501


@pytest.mark.parametrize("headers", [{"Content_Length": str(2 << 20)}, {"Content_Length": "-1"}, {"Content_Length": None}, {"Transfer_Encoding": "chunked"}])
def test_bodies_have_a_known_small_size(web, headers):
    assert ask(web, "POST", "/api/run", b"", **headers)[0] == 413


# ---------- what it can do ----------
def test_there_is_no_way_to_publish_or_to_spend(web):
    assert set(ACTIONS) == {"/api/save", "/api/run", "/api/cancel"}
    for path in ("/api/publish", "/api/approve", "/publish", "/api/run/publish"):
        assert ask(web, "POST", path, {"project": "影片"})[0] == 404 == ask(web, "GET", path)[0]
    started = []
    web.studio.runner.add = lambda name, action, cmd: started.append(cmd) or {}
    for action in ("film", "draft"):
        assert ask(web, "POST", "/api/run", {"project": "影片", "action": action})[0] == 200
    assert [c[:5] for c in started] == [[sys.executable, "-P", "-m", "framecraft", "autopilot"]] * 2
    assert [c[8:] for c in started] == [["--ab"], ["--ab", "--draft"]]
    for bad in ({"action": "publish"}, {"action": "film", "args": ["--approve-publish"]}, {"action": "film", "command": "x"}, {"action": "film", "engine": "x"},
                {"action": "film --submit"},                {"action": "film", "workflow": "w.json"}, {"action": "covers", "variant": "../A"}, {}):
        assert ask(web, "POST", "/api/run", {"project": "影片"} | bad)[0] == 422
    assert len(started) == 2
    code = (ROOT / "framecraft/studio/server.py").read_text(encoding="utf-8")
    assert "shell=True" not in code and not re.search(r"import.*publish|publish_all|--submit\"", code)


def test_a_film_on_hold_shows_the_command_only(web, root):
    p = root / "影片"
    assert ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]["publish"] is None
    (p / "report.json").write_text(json.dumps({"status": "HOLD", "brief_sha256": sha(p), "variants": "AB", "stages": [], "x": float("-inf")}), encoding="utf-8")
    r = ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]
    assert r["publish"]["folder"] == str(root.resolve()) and len(r["publish"]["commands"]) == 2 and r["report"]["x"] is None
    assert all("autopilot" in c and "影片/brief.json" in c and "--approve-publish" in c for c in r["publish"]["commands"]) and "--variant B" in r["publish"]["commands"][1]
    (p / "report.json").write_text(json.dumps({"status": "FAIL", "variants": "A", "stages": []}), encoding="utf-8")
    assert ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]["publish"] is None


def test_a_folder_name_cannot_become_an_instruction(monkeypatch):
    bad = "a$(calc)"
    if os.name == "nt":
        assert all("rename" in command(["framecraft", x]) for x in (bad, 'a"b', "a`b", "a%PATH%", "a\u201db")) and command(["framecraft", "a b & c"]) == 'framecraft "a b & c"'
    else:
        assert command(["framecraft", bad]) == f"framecraft '{bad}'"


# ---------- the folder ----------
def test_only_projects_and_their_films_are_served(web, root):
    assert ask(web, "GET", "/api/projects")[1]["projects"] == ["影片"]
    for name in ("../outside", "..", str(root.parent / "outside"), "no project", "", "影片/../../outside"):
        from urllib.parse import quote
        assert ask(web, "GET", f"/api/project?name={quote(name)}")[0] == 404
        assert ask(web, "POST", "/api/run", {"project": name, "action": "film"})[0] == 404
        assert media(web, project=name)[0] == 404
    for file in ("secret.txt", "brief.json", "../影片/film_A.mp4", "film_A.mp4/../secret.txt", "film_C.mp4", "covers_A/../secret.txt", "film_A.mp4\n", "film_A.mp4\0"):
        assert media(web, file)[0] == 404
    for path in ("/../server.py", "/server.py", "/%2e%2e/server.py", "/__init__.py"):
        assert ask(web, "GET", path)[0] == 404


def test_links_that_lead_out_are_refused(web, root):
    try:
        (root / "link").symlink_to(root.parent / "outside", target_is_directory=True)
        (root / "影片/film_B.mp4").symlink_to(root.parent / "outside/brief.json")
    except OSError:  # Windows without the right to make links: a junction needs none, and stands for the folder
        import _winapi
        _winapi.CreateJunction(str(root.parent / "outside"), str(root / "link"))
        _winapi.CreateJunction(str(root.parent / "outside"), str(root / "影片/covers_A"))
        (root.parent / "outside/cover_1.png").write_bytes(b"x")
        assert media(web, "covers_A/cover_1.png")[0] == 403
    else:
        assert media(web, "film_B.mp4")[0] == 403
    assert ask(web, "GET", "/api/projects")[1]["projects"] == ["影片"] and ask(web, "GET", "/api/project?name=link")[0] == 404


def test_a_brief_is_checked_before_it_is_kept(web, root):
    path = root / "影片/brief.json"
    p = ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]
    good = json.loads(p["brief"])
    good["meta"]["title"] = EVIL
    text = json.dumps(good, ensure_ascii=False)

    def save(text, sha=p["sha256"]):
        return ask(web, "POST", "/api/save", {"project": "影片", "text": text, "sha256": sha})[0]

    outside = json.loads(p["brief"])
    outside["shots"][0] = {"picture": "p", "cause": "c", "seconds": 1, "source": str(root.parent / "outside/brief.json")}
    assert (save("{"), save("{}"), save(json.dumps(outside)), save(text, "0" * 64)) == (422, 422, 403, 409) and path.read_bytes() == DEMO.read_bytes()
    assert save(text) == 200 and path.read_text(encoding="utf-8") == text
    assert save(text) == 409  # the page has to know the new state first
    path.write_text(json.dumps(outside), encoding="utf-8")
    assert ask(web, "POST", "/api/run", {"project": "影片", "action": "film"})[0] == 403


# ---------- 206 ----------
@pytest.mark.parametrize("header, want", [
    ("bytes=0-1", (0, 1)), ("bytes=100-", (100, 999)), ("bytes=-10", (990, 999)), ("bytes=990-5000", (990, 999)), ("bytes=-5000", (0, 999)), (None, None), ("bytes=5-2", None),
    ("bytes=0-1,5-6", None), ("items=0-1", None), ("bytes=-", None), ("bytes=a-b", None), ("bytes=1000-", ValueError), ("bytes=-0", ValueError)])
def test_byte_ranges(header, want):
    if want is ValueError:
        with pytest.raises(ValueError):
            byte_range(header, 1000)
    else:
        assert byte_range(header, 1000) == want


def test_a_player_gets_the_part_it_asks_for(web, root):
    whole = (root / "影片/film_A.mp4").read_bytes()
    code, h, got = media(web)
    assert (code, h["Accept-Ranges"], h["Content-Type"], h["Content-Length"]) == (200, "bytes", "video/mp4", "256000") and got == whole and "Content-Range" not in h
    code, h, got = media(web, Range="bytes=0-1")  # the first question of Safari
    assert (code, h["Content-Range"], h["Content-Length"], got) == (206, "bytes 0-1/256000", "2", whole[:2])
    code, h, got = media(web, Range="bytes=70000-200000")
    assert (code, h["Content-Range"]) == (206, "bytes 70000-200000/256000") and got == whole[70000:200001]
    code, h, got = media(web, Range="bytes=-300")
    assert code == 206 and got == whole[-300:]
    code, h, got = media(web, Range="bytes=256000-")
    assert (code, h["Content-Range"], got) == (416, "bytes */256000", b"")
    code, h, got = media(web, method="HEAD", Range="bytes=0-99")
    assert (code, h["Content-Length"], got) == (206, "100", b"")
    assert media(web, Range="bytes=0-1", If_Range=h["ETag"])[0] == 206 and media(web, Range="bytes=0-1", If_Range='"old"')[0] == 200


def test_a_player_that_leaves_does_not_hurt(web, root):
    with open(root / "影片/film_A.mp4", "wb") as f:
        f.truncate(200 << 20)
    from urllib.parse import quote
    for _ in range(3):
        with socket.create_connection(web.server_address) as s:
            s.sendall(f"GET /media?project={quote('影片')}&file=film_A.mp4&token={web.studio.media_token} HTTP/1.1\r\nHost: {web.address}\r\n\r\n".encode())
            assert s.recv(100).startswith(b"HTTP/1.1 200")
    assert ask(web, "GET", "/api/projects")[0] == 200


# ---------- runs ----------
def wait(web, number, *states, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        row = next(j for j in web.studio.runner.rows() if j["job"] == number)
        if row["state"] in states:
            return row
        time.sleep(0.05)
    pytest.fail(f"job {number} is {row}")


def alive(pid):
    import subprocess
    if os.name == "nt":
        return str(pid) in subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(state) and state[0] != "Z"  # Z: it has ended, and its parent has not asked yet. macOS has no /proc to see that


@pytest.mark.skipif(os.name == "nt", reason="Windows has no such state")
def test_a_process_that_ended_is_not_alive_before_its_parent_asks():
    import subprocess
    p = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert alive(p.pid)
        p.stdin.close()
        end = time.monotonic() + 30
        while alive(p.pid) and time.monotonic() < end:
            time.sleep(0.05)
        assert p.returncode is None and not alive(p.pid)
    finally:
        p.kill()
        p.wait()
    assert not alive(p.pid)


def test_one_run_at_a_time_and_cancel_ends_the_whole_tree(web):
    run = web.studio.runner
    parent = "import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(300)']); print(p.pid, flush=True); time.sleep(300)"
    run.add("a", "film", [sys.executable, "-c", parent])
    run.add("b", "film", [sys.executable, "-c", "print('b')"])
    run.add("c", "film", [sys.executable, "-c", "import sys; sys.exit(1)"])
    with pytest.raises(studio.Refused):
        run.add("a", "draft", ["x"])
    wait(web, 1, "running")
    end = time.monotonic() + 30
    while not run.rows()[0]["log"] and time.monotonic() < end:
        time.sleep(0.05)
    pids = [run.jobs[0].process.pid, int(run.rows()[0]["log"][0])]
    assert [j["state"] for j in run.rows()] == ["running", "queued", "queued"] and all(map(alive, pids))
    assert ask(web, "POST", "/api/cancel", {"job": 1})[1]["state"] == "cancelled"
    assert wait(web, 2, "done")["log"] == ["b"] and wait(web, 3, "failed")
    time.sleep(0.3)
    assert not any(map(alive, pids)) and run.rows()[0]["state"] == "cancelled"
    assert ask(web, "POST", "/api/cancel", {"job": 99})[0] == 404 and ask(web, "POST", "/api/cancel", {"job": 2})[1]["state"] == "done"
    run.add("d", "film", ["/no/such/program"])
    assert "could not start" in wait(web, 4, "failed")["log"][0]


def test_the_brief_is_locked_while_its_project_runs(web):
    web.studio.runner.add("影片", "film", [sys.executable, "-c", "import time; time.sleep(300)"])
    p = ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]
    assert ask(web, "POST", "/api/save", {"project": "影片", "text": p["brief"], "sha256": p["sha256"]})[0] == 409


@needs_ffmpeg
@needs_font
def test_a_real_run_ends_with_a_film_and_covers(web, root):
    (root / "json.py").write_text("raise SystemExit('planted')", encoding="utf-8")  # the root is the working folder, and must not be a place for modules
    (root / "影片/film_A.mp4").unlink()
    d = json.loads(DEMO.read_text(encoding="utf-8"))
    (root / "影片/brief.json").write_text(json.dumps(d | {"hooks": d["hooks"][:1]}), encoding="utf-8")
    assert ask(web, "POST", "/api/run", {"project": "影片", "action": "film"})[0] == 200
    row = wait(web, 1, "done", "failed", "waiting", seconds=180)
    assert row["state"] == "done", row["log"]
    p = ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]
    assert p["report"]["status"] == "HOLD" and set(p["files"]) == {"film_A.mp4", "report_A.png"} and len(p["publish"]["commands"]) == 1
    assert ask(web, "POST", "/api/run", {"project": "影片", "action": "covers"})[0] == 200
    assert wait(web, 2, "done", "failed")["state"] == "done"
    p = ask(web, "GET", "/api/project?name=%E5%BD%B1%E7%89%87")[1]
    covers = p["covers"]["A"]["covers"]
    assert 1 <= len(covers) <= 5 and media(web, f"covers_A/{covers[0]['file']}")[2].startswith(b"\x89PNG")


# ---------- in a browser ----------
@needs_ffmpeg
def test_the_page_in_a_browser(web, root, make_video):
    pw = pytest.importorskip("playwright.sync_api")
    for v in "AB":
        shutil.copyfile(make_video(moving(48, 90, 160)), root / f"影片/film_{v}.mp4")
    film = {"technical": {}, "fails": [EVIL], "warnings": [], "encoder_used": "libx264", "fallback_reason": EVIL}
    (root / "影片/report.json").write_text(json.dumps({"status": "HOLD", "brief_sha256": sha(root / "影片"), "variants": "AB", "stages": [
        {"name": EVIL, "status": "HOLD", "detail": EVIL, "error_code": "", "films": {"A": film}}]}), encoding="utf-8")
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except pw.Error:
            pytest.skip("Chromium not installed")
        page, errors, urls = browser.new_page(), [], []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: urls.append(r.url))
        page.goto(web.link)
        page.click("nav button")
        page.wait_for_selector("#stages td")
        assert page.url == f"http://{web.address}/" and web.studio.token not in page.evaluate("JSON.stringify([location.href, document.referrer, document.cookie])")
        assert not any(web.studio.token in u for u in urls[1:]) and all(u.startswith(f"http://{web.address}/") for u in urls)
        assert page.inner_text("#stages td") == EVIL and page.locator("main img[src=x]").count() == 0 and page.title() == "FrameCraft Studio"
        assert page.locator("#films video").count() == 2 and "--approve-publish" in page.inner_text("#commands") and page.locator("#hold button").count() == 0
        # evaluate(), because the policy of the page also stops the eval that wait_for_function() needs
        page.evaluate("Promise.all([...document.querySelectorAll('video')].map(v => v.error || v.readyState || new Promise(r => v.onloadedmetadata = v.onerror = r)))")
        if page.evaluate("document.createElement('video').canPlayType('video/mp4; codecs=\"avc1.42E01E\"')"):  # builds without H.264 exist
            at = page.evaluate("new Promise(r => { const v = document.querySelector('video'); v.onseeked = () => r(v.currentTime); v.currentTime = 1.5; })")
            assert at == 1.5
        page.fill("#brief", page.input_value("#brief").replace("}", " }", 1))
        page.click("#save")
        page.wait_for_selector("#stale")
        assert page.locator("#hold").is_hidden() and page.inner_text("#commands") == ""  # the film on the page is not the one of this brief
        page.fill("#brief", "{")
        page.click("#save")
        page.wait_for_selector("#status.error")
        page.set_viewport_size({"width": 390, "height": 800})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        assert [e for e in errors if "422" not in e] == []
        browser.close()
