import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from conftest import ROOT

from framecraft import cli, doctor
from framecraft.publish import PLATFORMS

GOOD = {"framecraft-studio": "1.1.0", "opencv-python-headless": "4.13"}


def by(rows):
    return {r["check"]: r for r in rows}


def test_the_other_framecraft_is_an_error_with_a_fix():
    assert {r["status"] for r in doctor.conflicts(GOOD)} == {"ok"}
    r = by(doctor.conflicts({**GOOD, "framecraft": "0.3"}))["package name"]
    assert r["status"] == "error" and "uninstall -y framecraft framecraft-studio" in r["fix"] and 'install "framecraft-studio @ git+https://' in r["fix"]


@pytest.mark.parametrize("extra", ["opencv-python", "opencv-contrib-python", "opencv-contrib-python-headless"])
def test_two_opencv_distributions_are_an_error_with_a_fix(extra):
    r = by(doctor.conflicts({**GOOD, extra: "4.12"}))["opencv"]
    assert r["status"] == "error" and extra in r["fix"] and "--force-reinstall" in r["fix"]
    assert by(doctor.conflicts({"framecraft-studio": "1.1.0"}))["opencv"]["status"] == "error"


def test_conflicts_are_read_from_the_real_metadata(tmp_path, monkeypatch, capsys):
    for name in ("framecraft", "OpenCV_Python"):
        d = tmp_path / f"{name}-0.1.dist-info"
        d.mkdir()
        (d / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    have = doctor.installed()
    assert have["framecraft"] == have["opencv-python"] == "0.1"
    assert cli.main(["doctor", "--json"]) == 1
    r = json.loads(capsys.readouterr().out)
    assert r["ok"] is False and by(r["checks"])["package name"]["status"] == "error"


def test_values_of_tokens_are_never_printed(monkeypatch, capsys):
    names = [e for c in PLATFORMS.values() for e in (*c.env, *getattr(c, "refresh_env", ()))]
    monkeypatch.setenv("FRAMECRAFT_COMFY_URL", "http://127.0.0.1:9/private-name")
    for args in (["doctor"], ["doctor", "--json"]):
        for e in names:
            monkeypatch.delenv(e, raising=False)
        cli.main(args)
        got = capsys.readouterr().out
        assert all(f"{e} not set" in got for e in names)
        for e in names:
            monkeypatch.setenv(e, "s3cret-value")
        cli.main(args)
        got = capsys.readouterr()
        assert "s3cret" not in got.out + got.err and "private-name" not in got.out + got.err
        assert all(f"{e} set" in got.out for e in names) and got.out.count("not supported") == 3


def test_comfyui_is_asked_only_with_an_address(monkeypatch):
    for e in ("FRAMECRAFT_COMFY_URL", "FRAMECRAFT_COMFY_LOCAL_URL"):
        monkeypatch.delenv(e, raising=False)
    assert "not checked" in doctor.comfyui(None)[0]["detail"]

    class Stats(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers["Authorization"] is None
            self.send_response(200 if self.path == "/system_stats" else 404)
            self.end_headers()

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stats)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert doctor.comfyui(f"http://127.0.0.1:{server.server_port}/")[0]["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
    assert doctor.comfyui("http://127.0.0.1:9")[0]["status"] == "warning"


def test_doctor_runs_when_opencv_is_broken(tmp_path):
    (tmp_path / "cv2.py").write_text("raise ImportError('broken by a second OpenCV')", encoding="utf-8")
    code = f"import sys; sys.path[:0] = [{str(tmp_path)!r}, {str(ROOT)!r}]; from framecraft.cli import main; sys.exit(main(['doctor', '--json']))"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, cwd=tmp_path)
    r = json.loads(p.stdout)
    assert p.returncode == 1 and by(r["checks"])["dependencies"]["detail"] == "cannot import cv2 (ImportError)"
