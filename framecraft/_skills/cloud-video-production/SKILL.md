---
name: cloud-video-production
description: Take a video from a brief to a checked upload package with framecraft, or plan and render single shots on Flow, Colab, ComfyUI, Diffusers or Blender. Use for a complete short video, an A/B pair of openings, start/end-frame jobs, credit limits, building a master from clips, or publishing to YouTube Shorts, TikTok, Instagram Reels, X, Bilibili, Xiaohongshu or Douyin.
---

# Video production

Plan first. `plan` is offline, free and lists every problem at once. `submit` spends time or credits: get approval for the job list before it. Never add `--force-resend` on your own: it sends a shot again, to fal.ai or to ComfyUI, and that can cost again.

## A whole film

```bash
framecraft doctor
framecraft autopilot --demo --out out/demo
framecraft autopilot examples/brief.json --ab --out out/orbit
framecraft autopilot --topic "How rivers bend" --out out/rivers
framecraft publish --video out/orbit/film_A.mp4 --platforms all --meta examples/publish_meta.json --out out/orbit/publish
```

1. Copy `examples/brief.json`. Write picture and cause for each shot. With two hooks change one thing between them. `--template` only puts a title on sample material; it is not a film about that subject. `--topic` lets the model in `FRAMECRAFT_LLM_BASE_URL` plan one: check every fact in `brief.json` with the person, then run that file.
   `stock_query` on a shot fetches footage from Pexels or Pixabay. Look at each clip for people, brands and property; the licence does not clear them.
2. Run without `--submit` first. It plans, checks the budget and renders CPU shots only.
3. WAITING names the missing clip. Run again with `--submit`, or put the clip there, then repeat the command. Go on from `brief.json` in the output folder: it holds the shot ids.
4. FAIL has an `error_code` and a reason. Fix the brief or the shot, not the threshold.
5. RIGHTS_BLOCKED: ask the person about the licence of each named asset and enter it in `assets`. Never write `allowed` on a guess.
6. Watch the film at full size with sound.
7. No voice set up? `framecraft voice install` shows sources, size and licences. Add `--yes` only after the person agreed. Nobody has judged its default voice by ear, so let the person listen.

## Pauses, and an editor afterwards

```bash
framecraft trim-silence talk.mp4 --out talk --words words.json
framecraft export out/orbit/film_A.timeline.json --out for-editor
```

- `trim-silence` cuts film, sound and `words.json` at the same frames. Listen to the joins; lower `--threshold-db` when a soft voice gets lost.
- `export` needs separate tracks (`--voice`, `--bed`, `--foley`), never a mix. Read `lost` in `export_report.json` to the person and do not call the export complete.
- `framecraft transcribe talk.mp4 --out talk` writes `words.json` from a recording. It is what a machine heard: have it corrected before it becomes captions. The model is a download, so ask before `--yes`.
- `framecraft clean out` only lists old files. Show the list; add `--apply` only when the person says so, because nothing brings them back.
- A shot with `fetch` uses a source plugin. Its word on a licence counts for nothing: ask the person, as for RIGHTS_BLOCKED.

## Publishing

- Never add `--approve-publish`, `--confirm-rights` or `--force-republish` on your own. A person who watched the film has to ask for it.
- `--approve-publish` sends the film that is on HOLD and makes nothing. `APPROVAL_STALE`: run again without it and let the person watch the new film first. `PUBLISH_BLOCKED` does not mean that nothing was sent: read the status of each platform.
- Never ask for a token in chat and never write one to a file. The person sets the environment variable.
- `processing`: repeat the command later, it only asks. `unknown` or `already_sent`: look at the account first.
- Bilibili, Xiaohongshu and Douyin: hand over the package. Do not automate a login page.
- Set `made_with_ai`, `paid_partnership` and `own_brand` to what is true. Do not promise views.

## Pick a backend for one shot

| Need | Backend |
|---|---|
| Paid cloud video from text only | fal_video. Costs dollars: a person sets `--max-usd`. Never add `--accept-usd` on your own |
| Paid cloud video, start and end frame | flow (your own transport, Python only) |
| No GPU at hand, one job at a time | colab |
| Rented or own GPU server | comfy_remote |
| A model or workflow of your own in ComfyUI | custom, see `examples/comfy_workflows/README.md` |
| GPU in this machine | comfy_local or diffusers_local |
| Exact 3D product or object | colab or blender_local, same job file |

## Single shots

```bash
framecraft backends
framecraft lock start.png end.png
framecraft plan colab job.json
framecraft submit colab job.json --out jobs
framecraft comfy-queue
framecraft plan blender_local examples/job_scene3d.json
framecraft plan custom examples/job_comfy_custom.json
framecraft assemble timeline.json --out master.mp4
```

1. Lock frames by hash; paste the output into `frames` of the job.
2. Prompt = subject, one motion, its physical cause, camera, light. One motion per shot.
3. Engine in `params.engine`: wan (4n+1 frames, size multiple of 16), ltx (8n+1, multiple of 32), cogvideox (4n+1, start frame only in Diffusers). Autopilot applies these rules itself. For `custom` set `bind` and `frame_step`; ask for the licence of its models and enter it in `params.rights`, never on a guess.
4. Several jobs: build `Task` objects, then `schedule()` and `verify_schedule()` from `framecraft/orchestration/cpm_dag.py`.
5. View every frame of a take at full size before choosing the trim. Good motion often sits outside the planned range.
6. Assemble. Cuts must cover the film without gaps, and no source frame is used twice.

## Stop when

- Flow reports `FlowHalted`: the balance does not add up. A person checks it and calls `clear_halt()`.
- A send has an unknown result: never send the same id again.
- A service shows a login, CAPTCHA or limit: report it. Do not work around it.
