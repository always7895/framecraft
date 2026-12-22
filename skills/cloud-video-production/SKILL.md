---
name: cloud-video-production
description: Plan and render AI video shots with framecraft on Flow, Colab, remote or local ComfyUI, Diffusers or Blender, then schedule and assemble them. Use for start/end-frame video jobs, switching between cloud and local rendering, credit limits, or building a master from clips.
---

# Video production

Plan first. `plan` is offline, free and lists every problem at once. `submit` spends time or credits: get approval for the job list before it.

## Pick a backend

| Need | Backend |
|---|---|
| Paid cloud video, start and end frame | flow (your own transport, Python only) |
| No GPU at hand, one job at a time | colab |
| Rented or own GPU server | comfy_remote |
| GPU in this machine | comfy_local or diffusers_local |
| Exact 3D product or object | colab or blender_local, same job file |

## Steps

```bash
framecraft backends
framecraft lock start.png end.png
framecraft plan colab job.json
framecraft submit colab job.json --out jobs
framecraft comfy-queue
framecraft plan blender_local examples/job_scene3d.json
framecraft assemble timeline.json --out master.mp4
```

1. Lock frames by hash; paste the output into `frames` of the job.
2. Prompt = subject, one motion, its physical cause, camera, light. One motion per shot.
3. Engine in `params.engine`: wan (4n+1 frames, size multiple of 16), ltx (8n+1, multiple of 32), cogvideox (4n+1, start frame only in Diffusers).
4. Several jobs: build `Task` objects, then `schedule()` and `verify_schedule()` from `framecraft/orchestration/cpm_dag.py`.
5. View every frame of a take at full size before choosing the trim. Good motion often sits outside the planned range.
6. Assemble. Cuts must cover the film without gaps, and no source frame is used twice.

## Stop when

- Flow reports `FlowHalted`: the balance does not add up. A person checks it and calls `clear_halt()`.
- A send has an unknown result: never send the same id again.
- A service shows a login, CAPTCHA or limit: report it. Do not work around it.
