"""Remote ComfyUI over HTTP (RunPod, Colab tunnel or self-hosted). Reads FRAMECRAFT_COMFY_URL and optional FRAMECRAFT_COMFY_TOKEN.

Stills use FLUX.1 schnell. Video uses params.engine: wan (default, Wan 2.2), ltx (LTX-Video) or cogvideox. Wan, LTX and FLUX use core
nodes only. CogVideoX needs the custom nodes kijai/ComfyUI-CogVideoXWrapper on the server.
Frames come back as PNG, so frame count and pixels survive until the final encode.
"""
from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from pydantic import Field, field_validator

from framecraft.media import Encoder, probe, read_image

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .registry import known_model, model

_WAN22, _WAN21 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
_REV = {_WAN22: "5df3a4a3ed0628002308022198249dbbbd045d09", _WAN21: "ddc3310a3aea914622253a6ef0f14b114ef62f3d",
        "Comfy-Org/flux1-schnell": "d31e04067066d92c55ece2b01748dcc337725d7a"}


def _model(repo: str, path: str, folder: str, sha256: str) -> dict:
    return {"repo": repo, "revision": _REV[repo], "path": path, "folder": folder, "sha256": sha256}


VIDEO_MODELS = [
    _model(_WAN22, "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models",
           "6122e79d55e0f235698d11d657f3b196c5273c830da00b2b013c5a048d5e6a42"),
    _model(_WAN22, "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "diffusion_models",
           "5471a457b6ac404202a5fbe6c11595a3d5641fc766b00f38763f72303fffc21e"),
    _model(_WAN21, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders",
           "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    _model(_WAN21, "split_files/vae/wan_2.1_vae.safetensors", "vae", "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
]
IMAGE_MODELS = [_model("Comfy-Org/flux1-schnell", "flux1-schnell-fp8.safetensors", "checkpoints",
                       "ead426278b49030e9da5df862994f25ce94ab2ee4df38b556ddddb3db093bf72")]


class ComfyParams(Strict):
    """params of a ComfyUI job. files replaces model names by graph node, for example {"high": "my_quantised_model.safetensors"}."""
    engine: str = "wan"
    steps: int | None = Field(default=None, ge=2, le=200)
    cfg: float | None = Field(default=None, ge=0, le=30)
    files: dict[str, str] = {}

    @field_validator("engine")
    @classmethod
    def _engine(cls, v):
        return known_model("comfy_remote", v)


def comfy_errors(job: JobSpec) -> list[str]:
    try:
        p = ComfyParams(**job.params)
    except (ValueError, TypeError) as e:
        return [str(e)]
    family = model("comfy_remote", {"engine": p.engine})
    out, (grid, step) = [], (family.grid, family.step) if job.kind == "video" else (16, 1)
    if not job.prompt.strip():
        out.append("prompt is empty")
    if job.width % grid or job.height % grid:
        out.append(f"size {job.width}x{job.height} must be a multiple of {grid}, for example {'704x1280' if grid == 32 else '720x1280'}")
    if job.kind == "video":
        if not job.frames:
            out.append("video needs a start frame")
        if job.num_frames % step != 1:
            out.append(f"num_frames {job.num_frames} must be {step}n+1, for example 81")
    if not out and p.files and job.kind in ("video", "image") and (bad := set(p.files) - {k for k, v in build_workflow(job).items() if v["class_type"] in LOADERS}):
        out.append(f"files names unknown loader nodes {sorted(bad)}")
    return out


def input_name(job: JobSpec, slot: str) -> str:
    """Content-addressed upload name: no local path leaks out and retries cannot collide."""
    path, sha = (job.frames.start, job.frames.start_sha256) if slot == "start" else (job.frames.end, job.frames.end_sha256)
    return f"framecraft_{sha[:16]}{path.suffix.lower()}"


def build_workflow(job: JobSpec) -> dict:
    """ComfyUI API-format graph. Pure function of the job."""
    p = ComfyParams(**job.params)
    g = _flux(job, p) if job.kind == "image" else {"wan": _wan, "ltx": _ltx, "cogvideox": _cogvideox}[p.engine](job, p)
    for node, name in p.files.items():
        if node in g and (key := LOADERS.get(g[node]["class_type"])):
            g[node]["inputs"][key] = name
    return g


LOADERS = {"CheckpointLoaderSimple": "ckpt_name", "UNETLoader": "unet_name", "CLIPLoader": "clip_name", "VAELoader": "vae_name",
           "DownloadAndLoadCogVideoModel": "model"}


def n(cls: str, **inputs) -> dict:
    return {"class_type": cls, "inputs": inputs}


def _flux(job: JobSpec, p: ComfyParams) -> dict:
    return {
        "ckpt": n("CheckpointLoaderSimple", ckpt_name=IMAGE_MODELS[0]["path"]),
        "pos": n("CLIPTextEncode", clip=["ckpt", 1], text=job.prompt),
        "neg": n("CLIPTextEncode", clip=["ckpt", 1], text=""),
        "latent": n("EmptySD3LatentImage", width=job.width, height=job.height, batch_size=1),
        "sample": n("KSampler", model=["ckpt", 0], positive=["pos", 0], negative=["neg", 0], latent_image=["latent", 0], seed=job.seed,
                    steps=p.steps or 4, cfg=1.0 if p.cfg is None else p.cfg, sampler_name="euler", scheduler="simple", denoise=1.0),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["ckpt", 2]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"framecraft/{job.id}"),
    }


def _wan(job: JobSpec, p: ComfyParams) -> dict:
    files = [Path(m["path"]).name for m in VIDEO_MODELS]
    steps, cfg, shift = p.steps or 20, 3.5 if p.cfg is None else p.cfg, 8.0
    split = steps // 2
    g = {
        "high": n("UNETLoader", unet_name=files[0], weight_dtype="default"),
        "low": n("UNETLoader", unet_name=files[1], weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name=files[2], type="wan"),
        "vae": n("VAELoader", vae_name=files[3]),
        "high_s": n("ModelSamplingSD3", model=["high", 0], shift=shift),
        "low_s": n("ModelSamplingSD3", model=["low", 0], shift=shift),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=job.prompt),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
        "start": n("LoadImage", image=input_name(job, "start")),
        "flf": n("WanFirstLastFrameToVideo", positive=["pos", 0], negative=["neg", 0], vae=["vae", 0], width=job.width, height=job.height,
                 length=job.num_frames, batch_size=1, start_image=["start", 0]),
    }
    if job.frames.end:
        g["end"] = n("LoadImage", image=input_name(job, "end"))
        g["flf"]["inputs"]["end_image"] = ["end", 0]
    common = dict(noise_seed=job.seed, steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple", positive=["flf", 0], negative=["flf", 1])
    g |= {
        "sample_high": n("KSamplerAdvanced", model=["high_s", 0], latent_image=["flf", 2], add_noise="enable", start_at_step=0, end_at_step=split,
                         return_with_leftover_noise="enable", **common),
        "sample_low": n("KSamplerAdvanced", model=["low_s", 0], latent_image=["sample_high", 0], add_noise="disable", start_at_step=split,
                        end_at_step=10000, return_with_leftover_noise="disable", **common),
        "decode": n("VAEDecode", samples=["sample_low", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"framecraft/{job.id}"),
    }
    return g


def _ltx(job: JobSpec, p: ComfyParams) -> dict:
    """LTX-Video with guides on the first and last frame. The guides are appended to the latent, so LTXVCropGuides removes them before decoding."""
    g = {
        "ckpt": n("CheckpointLoaderSimple", ckpt_name="ltx-video-2b-v0.9.5.safetensors"),
        "clip": n("CLIPLoader", clip_name="t5xxl_fp16.safetensors", type="ltxv"),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=job.prompt),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
        "latent": n("EmptyLTXVLatentVideo", width=job.width, height=job.height, length=job.num_frames, batch_size=1),
        "start": n("LoadImage", image=input_name(job, "start")),
        "start_p": n("LTXVPreprocess", image=["start", 0], img_compression=35),
        "guide": n("LTXVAddGuide", positive=["pos", 0], negative=["neg", 0], vae=["ckpt", 2], latent=["latent", 0], image=["start_p", 0], frame_idx=0, strength=1.0),
    }
    last = "guide"
    if job.frames.end:
        g["end"] = n("LoadImage", image=input_name(job, "end"))
        g["end_p"] = n("LTXVPreprocess", image=["end", 0], img_compression=35)
        g["guide_end"] = n("LTXVAddGuide", positive=["guide", 0], negative=["guide", 1], vae=["ckpt", 2], latent=["guide", 2], image=["end_p", 0], frame_idx=-1, strength=1.0)
        last = "guide_end"
    return g | {
        "cond": n("LTXVConditioning", positive=[last, 0], negative=[last, 1], frame_rate=float(job.fps)),
        "sigmas": n("LTXVScheduler", steps=p.steps or 30, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1, latent=[last, 2]),
        "sampler": n("KSamplerSelect", sampler_name="euler"),
        "sample": n("SamplerCustom", model=["ckpt", 0], add_noise=True, noise_seed=job.seed, cfg=3.0 if p.cfg is None else p.cfg, positive=["cond", 0],
                    negative=["cond", 1], sampler=["sampler", 0], sigmas=["sigmas", 0], latent_image=[last, 2]),
        "crop": n("LTXVCropGuides", positive=["cond", 0], negative=["cond", 1], latent=["sample", 0]),
        "decode": n("VAEDecode", samples=["crop", 2], vae=["ckpt", 2]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"framecraft/{job.id}"),
    }


def _cogvideox(job: JobSpec, p: ComfyParams) -> dict:
    """The base image-to-video model takes a start frame only; an end frame needs the interpolation model. Both were trained at 720x480, 49 frames."""
    model = "feizhengcong/CogvideoX-Interpolation" if job.frames.end else "THUDM/CogVideoX-5b-I2V"
    scale = lambda src: n("ImageScale", image=[src, 0], upscale_method="lanczos", width=job.width, height=job.height, crop="center")  # noqa: E731
    g = {
        "model": n("DownloadAndLoadCogVideoModel", model=model, precision="bf16"),
        "clip": n("CLIPLoader", clip_name="t5xxl_fp16.safetensors", type="sd3"),
        "pos": n("CogVideoTextEncode", clip=["clip", 0], prompt=job.prompt),
        "neg": n("CogVideoTextEncode", clip=["clip", 0], prompt=job.negative_prompt),
        "start": n("LoadImage", image=input_name(job, "start")),
        "start_s": scale("start"),
        "encode": n("CogVideoImageEncode", vae=["model", 1], start_image=["start_s", 0], enable_tiling=True),
    }
    if job.frames.end:
        g |= {"end": n("LoadImage", image=input_name(job, "end")), "end_s": scale("end")}
        g["encode"]["inputs"]["end_image"] = ["end_s", 0]
    return g | {
        "sample": n("CogVideoSampler", model=["model", 0], positive=["pos", 0], negative=["neg", 0], num_frames=job.num_frames, steps=p.steps or 50,
                    cfg=6.0 if p.cfg is None else p.cfg, seed=job.seed, scheduler="CogVideoXDDIM", image_cond_latents=["encode", 0]),
        "decode": n("CogVideoDecode", vae=["model", 1], samples=["sample", 0], enable_vae_tiling=True, tile_sample_min_height=240, tile_sample_min_width=360,
                    tile_overlap_factor_height=0.2, tile_overlap_factor_width=0.2, auto_tile_size=True),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"framecraft/{job.id}"),
    }


def is_local(url: str) -> bool:
    host = urllib.parse.urlsplit(url).hostname or ""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost"  # a name such as 127.example.com is not local
    return ip.is_loopback or ip.is_unspecified


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None  # following one would forward the bearer token to another host


class ComfyRemoteBackend(RenderBackend):
    name = "comfy_remote"
    kinds = frozenset({"video", "image"})

    def __init__(self, out_dir: Path, url: str | None = None, token: str | None = None, *, allow_loopback: bool = False,
                 timeout_s: float = 3600, poll_s: float = 5):
        """allow_loopback is for an SSH tunnel to a remote machine; otherwise a local address is refused, so no local GPU is used by accident."""
        self.url = (url or os.environ.get("FRAMECRAFT_COMFY_URL", "")).rstrip("/")
        self._token = token or os.environ.get("FRAMECRAFT_COMFY_TOKEN")
        self.out_dir, self.timeout_s, self.poll_s = Path(out_dir), timeout_s, poll_s
        self._open = urllib.request.build_opener(_NoRedirect).open
        if self.url:
            local = is_local(self.url)
            if local and not allow_loopback:
                raise BackendError("the ComfyUI URL points to this machine; use ComfyLocalBackend, or pass allow_loopback=True for a tunnel to a remote GPU")
            if not local and not self.url.startswith("https://"):
                raise BackendError("a remote ComfyUI URL must use https")

    def validate(self, job: JobSpec) -> list[str]:
        return super().validate(job) + comfy_errors(job)

    def workflow(self, job: JobSpec) -> dict:
        return build_workflow(job)

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"workflow": build_workflow(job)})

    def _call(self, path: str, data: bytes | None = None, content_type: str = "application/json") -> bytes:
        headers = {"Content-Type": content_type} | ({"Authorization": f"Bearer {self._token}"} if self._token else {})
        try:
            with self._open(urllib.request.Request(self.url + path, data, headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            raise BackendError(f"ComfyUI {path.split('?')[0]} returned {e.code}: {e.read()[:500].decode('utf-8', 'replace')}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise BackendError(f"ComfyUI {path.split('?')[0]} unreachable: {getattr(e, 'reason', e)}") from None

    def queue_status(self) -> dict:
        """Prompt ids that are running and pending. Read-only."""
        if not self.url:
            raise BackendError("no ComfyUI URL is set")
        q = json.loads(self._call("/queue"))
        return {k: [item[1] for item in q.get(f"queue_{k}", [])] for k in ("running", "pending")}

    def _upload(self, path: Path, name: str) -> None:
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
        self._call("/upload/image", body, f"multipart/form-data; boundary={b}")

    def _wait(self, prompt_id: str) -> dict:
        """The outputs of a finished run, by node."""
        end = time.monotonic() + self.timeout_s
        while time.monotonic() < end:
            h = json.loads(self._call(f"/history/{prompt_id}")).get(prompt_id)
            if h:
                if h.get("status", {}).get("status_str") == "error":
                    raise BackendError(f"ComfyUI run {prompt_id} failed: {json.dumps(h['status'].get('messages', []))[-600:]}")
                return h["outputs"]
            time.sleep(self.poll_s)
        raise BackendError(f"ComfyUI run {prompt_id} timed out; it may still finish on the server")

    def _run(self, job: JobSpec, graph: dict, slots: list[str]) -> tuple[str, dict]:
        """Upload these keyframes, send the graph and wait: (prompt id, outputs by node)."""
        for slot in slots:
            self._upload(getattr(job.frames, slot), input_name(job, slot))
        r = json.loads(self._call("/prompt", json.dumps({"prompt": graph, "client_id": uuid.uuid4().hex}).encode()))
        if r.get("node_errors"):
            raise BackendError(f"ComfyUI rejected the workflow: {json.dumps(r['node_errors'])[:600]}")
        return r["prompt_id"], self._wait(r["prompt_id"])

    def _view(self, file: dict) -> bytes:
        return self._call("/view?" + urllib.parse.urlencode({k: file.get(k, "") for k in ("filename", "subfolder", "type")}))

    def refuse_busy(self, max_pending: int) -> None:
        q = self.queue_status()
        if (busy := len(q["running"]) + len(q["pending"])) > max_pending:
            raise BackendError(f"ComfyUI already has {busy} jobs, limit {max_pending}; try again later or raise max_pending")

    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        if not self.url:
            raise BackendError("set FRAMECRAFT_COMFY_URL; plan() works offline")
        prompt_id, outputs = self._run(job, build_workflow(job), [x for x in ("start", "end") if job.frames and getattr(job.frames, x)])
        images = outputs["save"]["images"]
        want = job.num_frames if job.kind == "video" else 1
        if len(images) != want:
            raise BackendError(f"got {len(images)} frames, expected {want}")
        folder = self.out_dir / job.id
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for i, im in enumerate(images):
            f = folder / f"{i:05d}.png"  # our own name; the server's is never used as a path
            f.write_bytes(self._view(im))
            files.append(f)
        out = files[0]
        if job.kind == "video":
            out = self.out_dir / f"{job.id}.mp4"
            with Encoder(out, job.width, job.height, job.fps) as enc:
                for f in files:
                    im = read_image(f)
                    if im.shape[:2] != (job.height, job.width):
                        raise BackendError(f"frame {f.name} is {im.shape[1]}x{im.shape[0]}")
                    enc.write(im.tobytes())
            if (got := probe(out)["frames"]) != want:
                raise BackendError(f"encoded {got} frames, expected {want}")
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata={"prompt_id": prompt_id})
