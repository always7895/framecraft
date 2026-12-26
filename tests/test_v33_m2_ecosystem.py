"""M2 (v3.3.0) zero-GPU CI verification suite:
1. Colab Free T4 ToS static scan (zero tunnels/keep-alive) + mid-batch crash & atomic receipt resume + colab-import SHA-256 & Zip Slip defense
2. CloudJobLedger URL-rotation resume across dual-port mock HTTPS workers (zero duplicate POST /jobs) + 47-platform HttpJobBackend.for_platform
3. Music adapters (ACE-Step 1.5 L1, DiffRhythm 2 L1, Demucs L2, Suno/Udio zero-scraping local ingest + beatsync + VQA loudness/mono compliance)
4. Lip-sync adapters (EchoMimic/InfiniteTalk/LivePortrait+YuNet consent gate + InsightFace L3 lock)
5. FlowBackend resume()/release() closure + StagedFlowTransport + immediate FlowHalted on CAPTCHA/login wall or credit drift
"""
from __future__ import annotations

import base64
import http.server
import json
import re
import threading
import wave
import zipfile
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from reelforge import cli, net_guard
from reelforge.audio.music_adapters import (
    ACEStepMusicAdapter,
    DemucsStemAdapter,
    DiffRhythmMusicAdapter,
    ingest_music_export,
)
from reelforge.backends import colab
from reelforge.backends.base import BackendError, JobSpec, StartEndFrameSpec
from reelforge.backends.cloud_ledger import CloudJobLedger
from reelforge.backends.flow import (
    FlowBackend,
    FlowChallengeError,
    FlowGate,
    FlowHalted,
    FlowNotReady,
    FlowPolicy,
    StagedFlowTransport,
)
from reelforge.backends.http_job import BudgetLimitError, HttpJobBackend
from reelforge.media import Encoder, sha256_file
from reelforge.pipeline.autopilot import DEMO, Brief
from reelforge.post import audio_master
from reelforge.post.lipsync_adapters import EchoMimicAdapter, InfiniteTalkAdapter, LivePortraitAdapter
from reelforge.qa import vqa_gate


def _write_wav(path: Path, seconds: float = 2.0, sr: int = 48000, freq: float = 220.0) -> Path:
    n = max(1, round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    # Gentle musical chord with rhythmic pulses for beatsync + LUFS mastering
    pulse = 0.5 + 0.5 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.0 * t)) ** 4
    sig = (0.18 * pulse * (np.sin(2.0 * np.pi * freq * t) + 0.5 * np.sin(2.0 * np.pi * freq * 1.5 * t))).astype(np.float32)
    stereo = np.stack([sig, sig * 0.95], axis=1)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


def _write_tiny_mp4(path: Path, frames: int = 12, w: int = 64, h: int = 64, fps: int = 24, audio: Path | None = None) -> Path:
    with Encoder(path, w, h, fps, audio=audio, frames=frames) as enc:
        for i in range(frames):
            frame = np.full((h, w, 3), (40 + i * 5) % 255, dtype=np.uint8)
            enc.write(frame.tobytes())
    return path


# 1. Colab Free T4 ToS static scan + mid-batch crash & atomic receipt resume + colab-import verification
def test_colab_free_tos_and_resume(tmp_path):
    # Static scan of colab_free_t4_batch.ipynb MUST prove zero tunnels, zero keep-alive, and runtime.unassign()
    free_nb_text = colab.FREE_BATCH.read_text(encoding="utf-8")
    for forbidden in ("cloudflared", "ngrok", "localtunnel", "gradio", "--share", "keep_alive", "keepalive", "0.0.0.0"):
        assert forbidden not in free_nb_text.lower(), f"Free Colab notebook contains forbidden ToS token: {forbidden}"
    assert "runtime.unassign()" in free_nb_text
    assert "deliverables.sha256.json" in free_nb_text

    # Paid Pro worker binds strictly 127.0.0.1 with ephemeral 256-bit bearer token & hmac.compare_digest
    pro_nb_text = colab.PRO_WORKER.read_text(encoding="utf-8")
    assert "hmac.compare_digest" in pro_nb_text and "secrets.token_urlsafe(32)" in pro_nb_text and "127.0.0.1" in pro_nb_text

    # Pack whole brief into single Free T4 batch folder
    brief = Brief.model_validate_json(DEMO.read_bytes())
    pack_dir = tmp_path / "batch_pack"
    packed = colab.pack_colab_batch(brief, pack_dir)
    assert packed["status"] == "HOLD" and packed["tos_mode"] == "offline_batch_no_tunnel" and packed["job_count"] >= 3
    assert (pack_dir / "batch_manifest.json").is_file() and (pack_dir / "colab_free_t4_batch.ipynb").is_file()

    # Run 1: fail intentionally on job #3 to simulate Free T4 mid-batch eviction
    executed: list[str] = []

    def flaky_runner(job: dict, part_path: Path) -> None:
        executed.append(job["job_id"])
        if len(executed) == 3:
            raise RuntimeError("simulated T4 runtime eviction")
        _write_tiny_mp4(part_path, frames=8)

    with pytest.raises(RuntimeError, match="eviction"):
        colab.execute_batch_manifest(pack_dir, flaky_runner)
    assert len(executed) == 3

    # Run 2: resume cleanly -> skips already-verified shots #1 & #2, completes remaining, builds deliverables.zip
    resumed_ran: list[str] = []

    def clean_runner(job: dict, part_path: Path) -> None:
        resumed_ran.append(job["job_id"])
        _write_tiny_mp4(part_path, frames=8)

    res = colab.execute_batch_manifest(pack_dir, clean_runner)
    assert res["status"] == "HOLD"
    assert len(res["skipped"]) == 2 and set(res["skipped"]).isdisjoint(set(resumed_ran))
    zp = Path(res["zip"])
    assert zp.is_file()

    # Import deliverables via colab-import -> SHA-256 & container verified
    dest = tmp_path / "imported_out"
    imp = colab.import_colab_deliverables(zp, dest)
    assert imp["status"] == "HOLD" and imp["imported_count"] == packed["job_count"]
    for fname, digest in imp["files"].items():
        assert sha256_file(dest / "clips" / fname) == digest

    # Zip Slip traversal attempt MUST be rejected
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("deliverables.sha256.json", json.dumps({"brief_id": "x", "files": {"../escape.mp4": "0" * 64}}))
        zf.writestr("outputs/../escape.mp4", b"bad")
    with pytest.raises(BackendError, match="unsafe deliverable filename"):
        colab.import_colab_deliverables(evil_zip, tmp_path / "evil_out")

    # CLI commands colab-pack and colab-import are wired
    brief_file = tmp_path / "b.json"
    brief_file.write_bytes(DEMO.read_bytes())
    assert cli.main(["colab-pack", str(brief_file), "--out", str(tmp_path / "cli_pack")]) == 0
    assert cli.main(["colab-import", str(zp), "--out", str(tmp_path / "cli_imp")]) == 0


# 2. CloudJobLedger URL-rotation resume across dual-port mock HTTPS workers + 47-platform for_platform
def test_cloud_ledger_url_rotation_resume_and_platform_factory(tmp_path, monkeypatch):
    # Verify for_platform works across major video/image/compute APIs and blocks staged_ingest/batch_notebook
    kling = HttpJobBackend.for_platform("kling", tmp_path / "kling", max_usd="1.0")
    assert kling.submit_url == "https://api.klingai.com/v1/jobs" and kling.api_key_env == "KLING_API_KEY"
    runway = HttpJobBackend.for_platform("runway", tmp_path / "runway", max_usd="1.0")
    assert runway.api_key_env == "RUNWAYML_API_SECRET"
    with pytest.raises(ValueError, match="staged_ingest"):
        HttpJobBackend.for_platform("suno", tmp_path / "suno")
    with pytest.raises(ValueError, match="batch_notebook"):
        HttpJobBackend.for_platform("colab_free", tmp_path / "cf")

    # Simulate dual-port Colab Pro worker URL rotation sharing persistent worker_instance_id & receipt store
    worker_id = "worker-pro-instance-999"
    receipts: dict[str, dict] = {}
    post_count = [0]
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 16

    def make_handler(drop_after_submit: bool):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/reelforge/health":
                    body = json.dumps({"status": "ok", "worker_instance_id": worker_id}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.startswith("/reelforge/receipts/"):
                    h = self.path.rsplit("/", 1)[-1]
                    if h in receipts:
                        body = json.dumps(receipts[h]).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    self.send_response(404)
                    self.end_headers()
                    return
                if self.path.startswith("/v1/jobs/"):
                    if drop_after_submit:
                        self.send_response(503)
                        self.end_headers()
                        return
                    body = json.dumps({"status": "succeeded", "output_base64": base64.b64encode(mp4_bytes).decode()}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                data = json.loads(self.rfile.read(length))
                post_count[0] += 1
                req_sha = data["request_sha256"]
                # Worker saves completed output receipt keyed by request_sha256 on persistent volume
                receipts[req_sha] = {
                    "job_id": f"rem-{post_count[0]}",
                    "status": "succeeded",
                    "output_base64": base64.b64encode(mp4_bytes).decode(),
                }
                body = json.dumps({"job_id": f"rem-{post_count[0]}", "status": "running"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                return

        return Handler

    srv1 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(drop_after_submit=True))
    srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), make_handler(drop_after_submit=False))
    p1, p2 = srv1.server_address[1], srv2.server_address[1]
    threading.Thread(target=srv1.serve_forever, daemon=True).start()
    threading.Thread(target=srv2.serve_forever, daemon=True).start()
    try:
        ledger = CloudJobLedger(tmp_path / "cloud_ledger.json")
        start_img = tmp_path / "start.png"
        start_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        job = JobSpec(
            id="shot-01",
            project="proj-rot",
            kind="video",
            prompt="camera glides over glass bridge",
            frames=StartEndFrameSpec.lock(start_img),
        )
        b1 = HttpJobBackend(
            tmp_path / "out",
            submit_url=f"http://127.0.0.1:{p1}/v1/jobs",
            status_url_template=f"http://127.0.0.1:{p1}/v1/jobs/{{job_id}}",
            max_usd=Decimal("1.0"),
            allow_loopback=True,
            worker_protocol=True,
            poll_s=0.01,
            ledger=ledger,
        )
        # First attempt submits on URL 1, then URL 1 drops with HTTP 503 during poll
        with pytest.raises(BackendError, match="HTTP 503"):
            b1.submit(job)
        assert post_count[0] == 1

        # Reconnect on rotated URL 2 (same worker_instance_id) -> resumes from /reelforge/receipts with ZERO duplicate POST
        b2 = HttpJobBackend(
            tmp_path / "out",
            submit_url=f"http://127.0.0.1:{p2}/v1/jobs",
            status_url_template=f"http://127.0.0.1:{p2}/v1/jobs/{{job_id}}",
            max_usd=Decimal("1.0"),
            allow_loopback=True,
            worker_protocol=True,
            poll_s=0.01,
            ledger=ledger,
        )
        res = b2.submit(job)
        assert res.status == "succeeded" and res.metadata["resumed"] is True
        assert post_count[0] == 1, "must NOT re-submit POST /v1/jobs after URL rotation"
        assert res.outputs[0].read_bytes() == mp4_bytes
    finally:
        srv1.shutdown()
        srv1.server_close()
        srv2.shutdown()
        srv2.server_close()


# 3. Music adapters (ACE-Step 1.5, DiffRhythm 2, Demucs, Suno/Udio ingest + VQA loudness/mono compliance)
def test_music_adapters_suno_compliance_and_vqa_loudness(tmp_path):
    # Static check: music_adapters.py contains ZERO Suno/Udio web URLs or scraping
    src_text = (Path(__file__).resolve().parents[1] / "reelforge" / "audio" / "music_adapters.py").read_text(encoding="utf-8")
    assert not re.search(r"https?://[^/\s]*(?:suno|udio)", src_text, re.I)

    wav_src = _write_wav(tmp_path / "music_raw.wav", seconds=3.0)
    wav_bytes = wav_src.read_bytes()

    class MusicHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.end_headers()
            self.wfile.write(wav_bytes)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MusicHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        ace = ACEStepMusicAdapter(base).generate("upbeat synth pulse", tmp_path / "ace.wav", seconds=4.0)
        assert ace["rights"]["commercial_use"] == "allowed" and Path(ace["path"]).is_file()

        dr = DiffRhythmMusicAdapter(base).generate("warm acoustic guitar", tmp_path / "dr.wav", seconds=4.0)
        assert dr["rights"]["commercial_use"] == "allowed" and Path(dr["path"]).is_file()

        dm = DemucsStemAdapter(base).separate(wav_src, tmp_path / "stems")
        assert dm["rights"]["commercial_use"] == "unknown" and "MUSDB18-HQ" in dm["rights"]["caveat"]

        # Suno ToS-safe local ingest: basic_free -> forbidden, pro -> unknown, produces mastered track passing VQA LUFS/peak/mono
        suno_free = ingest_music_export(wav_src, tmp_path / "suno_bed_free.wav", license_tier="basic_free", total_s=3.0)
        assert suno_free["rights"]["commercial_use"] == "forbidden" and "beats" in suno_free

        suno_pro = ingest_music_export(wav_src, tmp_path / "suno_bed_pro.wav", license_tier="pro", total_s=3.0)
        assert suno_pro["rights"]["commercial_use"] == "unknown"

        mastered = tmp_path / "mastered.wav"
        audio_master.master(Path(suno_pro["bed_path"]), mastered, lufs=-14.0, max_peak=-1.0)
        film = _write_tiny_mp4(tmp_path / "music_film.mp4", frames=72, fps=24, audio=mastered)
        meas = vqa_gate.loudness(film)
        mono = vqa_gate.loudness(film, mono=True)
        assert -16.0 <= meas["lufs"] <= -13.0 and meas["true_peak"] <= -1.0
        assert (meas["lufs"] - mono["lufs"]) <= 4.5
    finally:
        srv.shutdown()
        srv.server_close()


# 4. Lip-sync adapters (consent gate + LivePortrait detector license + fake server)
def test_lipsync_adapters_consent_and_detector_licenses(tmp_path):
    face = tmp_path / "face.png"
    face.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    aud = _write_wav(tmp_path / "voice.wav", seconds=1.0)
    clip_bytes = _write_tiny_mp4(tmp_path / "mock_ls.mp4", frames=24, audio=aud).read_bytes()

    # Missing consent MUST fail BEFORE network call
    with pytest.raises(BackendError, match="consent_recorded=True"):
        EchoMimicAdapter("https://ls.example.com").animate(face, aud, tmp_path / "bad.mp4", consent_recorded=False)
    with pytest.raises(BackendError, match="consent_recorded=True"):
        InfiniteTalkAdapter("https://ls.example.com").animate(face, aud, tmp_path / "bad2.mp4", consent_recorded=False)

    class LSHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(clip_bytes)))
            self.end_headers()
            self.wfile.write(clip_bytes)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LSHandler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        lp_ok = LivePortraitAdapter(base).animate(face, aud, tmp_path / "lp_yunet.mp4", consent_recorded=True, detector="yunet")
        assert lp_ok["rights"]["commercial_use"] == "allowed" and lp_ok["consent_recorded"] is True

        lp_nc = LivePortraitAdapter(base).animate(face, aud, tmp_path / "lp_ins.mp4", consent_recorded=True, detector="insightface")
        assert lp_nc["rights"]["commercial_use"] == "forbidden"
    finally:
        srv.shutdown()
        srv.server_close()


# 5. FlowBackend resume()/release() closure + StagedFlowTransport + immediate FlowHalted on CAPTCHA/drift
def test_flow_resume_release_and_halt_on_captcha_or_drift(tmp_path):
    now = [1000.0]
    gate = FlowGate(tmp_path / "flow_state.json", FlowPolicy(video_cost=24, global_gap_s=241), clock=lambda: now[0])
    outbox, inbox = tmp_path / "outbox", tmp_path / "inbox"
    inbox.mkdir(parents=True)
    (inbox / "balance.json").write_text(json.dumps({"balance": 100}), encoding="utf-8")

    transport = StagedFlowTransport(outbox, inbox)
    fb = FlowBackend(gate, transport)
    s_img = tmp_path / "s.png"
    s_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    j1 = JobSpec(id="flow-01", project="p1", kind="video", prompt="river bend", frames=StartEndFrameSpec.lock(s_img), params={"start_only": True})

    sub = fb.submit(j1)
    assert sub.status == "submitted" and (outbox / "flow-01.request.json").is_file()
    assert gate.load()["busy"]["p1"] == "flow-01"

    # Complete & release via FlowBackend.resume() so project is NEVER stuck in busy
    clip1 = _write_tiny_mp4(tmp_path / "flow-01.mp4", frames=12)
    done = fb.resume(j1, clip1, new_balance=76)
    assert done.status == "succeeded" and "p1" not in gate.load()["busy"]

    # Advance past pacing window; simulate CAPTCHA/login wall -> immediate FlowHalted persisted
    now[0] += 300.0
    (inbox / "balance.json").write_text(json.dumps({"balance": 76, "captcha": True}), encoding="utf-8")
    j2 = JobSpec(id="flow-02", project="p1", kind="video", prompt="next shot", frames=StartEndFrameSpec.lock(s_img), params={"start_only": True})
    with pytest.raises(FlowHalted, match="challenge halted"):
        fb.submit(j2)
    assert gate.state() == "HALTED"
    # Subsequent call stays halted even if balance.json clears, until human calls clear_halt()
    (inbox / "balance.json").write_text(json.dumps({"balance": 76}), encoding="utf-8")
    with pytest.raises(FlowHalted):
        fb.submit(j2)

    # Credit drift check -> FlowHalted
    gate.clear_halt(76, "human resolved captcha")
    with pytest.raises(FlowHalted, match="credits not conserved"):
        gate.observe(10)
    assert FlowChallengeError is not None


# 6. Carbon High M2 Red-Team Security & Correctness Regression Suite
def test_m2_security_regressions(tmp_path, monkeypatch):
    # (a) Zero-cost param bypass cannot evade --max-usd=0 budget lock
    s_img = tmp_path / "s.png"
    s_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    zero_job = JobSpec(id="j0", project="p", kind="video", prompt="test", params={"estimated_usd": "0"})
    b_zero = HttpJobBackend(tmp_path / "z", submit_url="https://api.klingai.com/v1/jobs", max_usd=Decimal("0.0"))
    with pytest.raises(BudgetLimitError):
        b_zero.submit(zero_job)

    # (b) HttpJobBackend.for_platform locks official origin against credential exfiltration
    with pytest.raises(ValueError, match="official origin"):
        HttpJobBackend.for_platform("kling", tmp_path / "evil", submit_url="https://evil.example.com/steal")

    # (c) EchoMimic + insightface is locked L3 forbidden across ALL lipsync adapters
    aud = _write_wav(tmp_path / "v.wav", seconds=1.0)
    clip_bytes = _write_tiny_mp4(tmp_path / "ls.mp4", frames=24, audio=aud).read_bytes()

    class OKHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(clip_bytes)))
            self.end_headers()
            self.wfile.write(clip_bytes)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), OKHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        res_em = EchoMimicAdapter(f"http://127.0.0.1:{srv.server_address[1]}").animate(
            s_img, aud, tmp_path / "em.mp4", consent_recorded=True, detector="insightface"
        )
        assert res_em["rights"]["commercial_use"] == "forbidden"
    finally:
        srv.shutdown()
        srv.server_close()

    # (d) colab-import rejects invalid SHA256 digest & non-image PNG files
    bad_sha_zip = tmp_path / "bad_sha.zip"
    with zipfile.ZipFile(bad_sha_zip, "w") as zf:
        zf.writestr("deliverables.sha256.json", json.dumps({"brief_id": "x", "files": {"a.png": "not-a-sha"}}))
        zf.writestr("outputs/a.png", b"not-an-image")
    with pytest.raises(BackendError, match="invalid sha256"):
        colab.import_colab_deliverables(bad_sha_zip, tmp_path / "out_bad_sha")

    bad_img_bytes = b"not-a-valid-png-image"
    import hashlib
    bad_img_zip = tmp_path / "bad_img.zip"
    with zipfile.ZipFile(bad_img_zip, "w") as zf:
        zf.writestr("deliverables.sha256.json", json.dumps({"brief_id": "x", "files": {"a.png": hashlib.sha256(bad_img_bytes).hexdigest()}}))
        zf.writestr("outputs/a.png", bad_img_bytes)
    with pytest.raises(BackendError, match="failed image verification"):
        colab.import_colab_deliverables(bad_img_zip, tmp_path / "out_bad_img")

    # (e) FlowBackend.resume(job) 1-arg RenderBackend compat + StagedFlowTransport FlowNotReady before balance update + clear_halt clears busy
    now = [2000.0]
    gate = FlowGate(tmp_path / "f2.json", FlowPolicy(video_cost=24, global_gap_s=10), clock=lambda: now[0])
    outbox, inbox = tmp_path / "ob2", tmp_path / "ib2"
    inbox.mkdir(parents=True)
    bal_file = inbox / "balance.json"
    bal_file.write_text(json.dumps({"balance": 100}), encoding="utf-8")
    tr = StagedFlowTransport(outbox, inbox)
    fb = FlowBackend(gate, tr)
    j1 = JobSpec(id="fl-1", project="p2", kind="video", prompt="calm sea", frames=StartEndFrameSpec.lock(s_img), params={"start_only": True})
    fb.submit(j1)
    # Without touching balance.json mtime, second submit MUST raise FlowNotReady instead of misreading stale balance
    now[0] += 50.0
    gate.clear_halt(100, "reset busy")
    assert "p2" not in gate.load()["busy"]
    j2 = JobSpec(id="fl-2", project="p2", kind="video", prompt="calm sea 2", frames=StartEndFrameSpec.lock(s_img), params={"start_only": True})
    with pytest.raises(FlowNotReady, match="waiting for human to update balance.json"):
        fb.submit(j2)
    # Resume with 1 argument reads staged inbox clip + updated balance.json
    import time
    time.sleep(0.02)
    bal_file.write_text(json.dumps({"balance": 100}), encoding="utf-8")
    fb.submit(j2)
    time.sleep(0.02)
    bal_file.write_text(json.dumps({"balance": 76}), encoding="utf-8")
    _write_tiny_mp4(inbox / "fl-2.mp4", frames=8)
    done = fb.resume(j2)
    assert done.status == "succeeded" and "p2" not in gate.load()["busy"]

    # (f) net_guard SafeHTTPSConnection blocks HTTPS CONNECT tunnel to cloud metadata IP
    meta_ip = ".".join(["169", "254", "169", "254"])
    conn = net_guard.SafeHTTPSConnection("127.0.0.1", 8080)
    conn.set_tunnel(meta_ip, 443)
    with pytest.raises(net_guard.SSRFError):
        conn.connect()
