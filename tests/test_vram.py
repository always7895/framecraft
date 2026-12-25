"""Unit tests for dynamic local GPU VRAM handoff (reelforge.vram) and router/backend hooks."""
from __future__ import annotations

import io
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

from reelforge import vram
from reelforge.backends.comfy_custom import ComfyCustomBackend
from reelforge.backends.comfy_local import ComfyLocalBackend
from reelforge.backends.local_llm_router import LocalLLMRouter, Route


class _Resp:
    def __init__(self, body: bytes = b"{}", status: int = 200):
        self._buf = io.BytesIO(body)
        self.status = status

    def read(self):
        return self._buf.read()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_free_comfy_vram_refuses_non_local():
    assert vram.free_comfy_vram("https://example.com:8188", force=True) is False


def test_free_comfy_vram_respects_local_gpu_disabled(monkeypatch):
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    with patch.object(vram._OPENER, "open") as mocked:
        assert vram.free_comfy_vram("http://127.0.0.1:8188", force=True) is False
        res = vram.release_local_gpu(min_free_mib=24000)
    mocked.assert_not_called()
    assert res == {"comfy_freed": False, "free_mib": None, "ok": True}


def test_free_vram_mib_respects_cuda_visible_devices(monkeypatch):
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    assert vram.free_vram_mib() is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert vram.free_vram_mib() is None
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,2")
    with patch("subprocess.run") as run_mock:
        run_mock.return_value = types.SimpleNamespace(stdout="24500\n")
        assert vram.free_vram_mib() == 24500
        assert run_mock.call_args[0][0][:3] == ["nvidia-smi", "-i", "1"]


def test_free_comfy_vram_skips_when_queue_busy(monkeypatch):
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    busy = json.dumps({"queue_running": [["id1"]], "queue_pending": []}).encode()
    calls = []

    def fake_open(req, timeout=None):
        calls.append(req.full_url)
        return _Resp(busy)

    with patch.object(vram._OPENER, "open", side_effect=fake_open):
        assert vram.free_comfy_vram("http://127.0.0.1:8188") is False
    assert calls == ["http://127.0.0.1:8188/queue"]


def test_free_comfy_vram_posts_free_when_idle(monkeypatch):
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    idle = json.dumps({"queue_running": [], "queue_pending": []}).encode()
    calls = []

    def fake_open(req, timeout=None):
        calls.append((req.full_url, req.get_method(), req.data))
        return _Resp(idle if req.full_url.endswith("/queue") else b"{}", status=200)

    with patch.object(vram._OPENER, "open", side_effect=fake_open):
        assert vram.free_comfy_vram("http://127.0.0.1:8188") is True
    assert len(calls) == 2
    assert calls[1][0] == "http://127.0.0.1:8188/free"
    assert calls[1][1] == "POST"
    assert json.loads(calls[1][2]) == {"unload_models": True, "free_memory": True}


def test_release_local_gpu_never_initializes_cuda(monkeypatch):
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    monkeypatch.setenv("REELFORGE_AUTO_FREE_COMFY", "0")
    emptied = []
    fake_cuda = types.SimpleNamespace(
        is_initialized=lambda: False,
        is_available=lambda: (_ for _ in ()).throw(AssertionError("must not call is_available when uninitialized")),
        empty_cache=lambda: emptied.append(1),
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    with patch.dict(sys.modules, {"torch": fake_torch}):
        res = vram.release_local_gpu()
    assert emptied == []
    assert res["ok"] is True


def test_llm_router_skips_vram_release_for_cpu_and_dead_routes():
    cpu_route = Route(name="cpu-local", url="http://127.0.0.1:18080/v1", model="m1", uses_gpu=False)
    dead_gpu = Route(name="dead-gpu", url="http://127.0.0.1:18081/v1", uses_gpu=True)
    router = LocalLLMRouter([dead_gpu, cpu_route])

    def fake_call(r, path, body=None, timeout=None):
        if r.name == "dead-gpu":
            from reelforge.backends.base import BackendError
            raise BackendError("connection refused")
        if path == "/models":
            return {"data": [{"id": "m1"}]}
        return {"choices": [{"message": {"content": '{"ok": true}'}}]}

    with patch.object(router, "_call", side_effect=fake_call), patch.object(vram, "release_local_gpu") as rel:
        val, used = router.ask("hi", {"type": "object"}, lambda d: d)
    assert val == {"ok": True} and used == "cpu-local"
    rel.assert_not_called()


def test_backends_expose_free_vram(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    loc = ComfyLocalBackend(tmp_path)
    cust_local = ComfyCustomBackend(tmp_path, url="http://127.0.0.1:8188")
    cust_remote = ComfyCustomBackend(tmp_path, url="https://comfy.example.com")
    with patch.object(vram, "free_comfy_vram", return_value=True) as mocked:
        assert loc.free_vram() is True
        assert cust_local.free_vram() is True
        assert cust_remote.free_vram() is False
    assert mocked.call_count == 2
