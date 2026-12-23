# FrameCraft

**English** | [繁體中文](README.zh-TW.md)

A video production engine for any genre, from a brief to an upload package. Cloud, local and programmatic backends share one job format. The result is scheduled, assembled frame by frame, measured by hard quality gates and packed for six platforms. No local GPU is required.

![Eight stages from brief to upload package, with the engines of stage 3](docs/demos/demo_pipeline_architecture.png)

FrameCraft checks structure: a moving first 2 seconds, rhythm, readable text, sound level, no frozen pictures, and two openings to test against each other. **It does not promise views.** Reach depends on your content, your account and your audience, so every forecast field says `UNVERIFIED`.

## See it run

Needs Python 3.11+ and FFmpeg.

```bash
pip install -e ".[dev,render]"
framecraft autopilot --demo --out out/demo
```

The demo works offline on the CPU: no key, no model, no browser. It took 8 seconds on a 16-thread desktop, and up to 14 when the machine was busy with other work. You get:

| File in `out/demo` | What it is |
|---|---|
| `film_A.mp4`, `film_B.mp4` | Two playable 9:16 films, same body, different hook |
| `report_A.png`, `report_B.png` | What the gates measured |
| `publish/` | Film, cover, texts and a check report per platform |
| `report.json`, `storyboard.json` | Every stage and every number |

## Skills and what they look like

All pictures are made by `python tools/make_demos.py` with the code in this repository. More detail: [docs/SKILLS_SHOWCASE.md](docs/SKILLS_SHOWCASE.md).

### Shader and light effects

![Four animated effects: a lit torus knot in GLSL, a nebula, caustics and light ribbons](docs/demos/demo_skill_glsl_shader.gif)

```bash
framecraft fx examples/fx_scene.json --out fx.mp4
```

The first panel is GLSL in Three.js, rendered by headless Chromium on the CPU (`playwright install chromium`). The others come from the `procedural` engine in plain NumPy.

### Kinetic text on a clean film gradient

![Text rises over moving light; measured contrast of three layers is shown next to it](docs/demos/demo_skill_kinetic_typography.gif)

```bash
framecraft assemble timeline.json --out master.mp4
```

`edge_band` fades in from the frame edge, `clean_shadow` follows the letters, `box` is a soft plate. The engine picks the weakest backing that keeps WCAG 4.5 on the encoded film. In this sample the lowest value of each layer is above 5.0.

### Quality gate: frozen background, contrast, loudness

![A gate report that fails a film because the background of its second shot is a still picture](docs/demos/demo_skill_vqa_frozen_bg.png)

```bash
framecraft vqa master.mp4
framecraft retention master.mp4 --timeline timeline.json
```

A subject that moves in front of a still picture fools a normal static check. This gate looks at the border of the picture and tolerates encoder pulses of up to 4 frames.

### One film, six platforms

![Check results of one film for six platforms, and the files of the upload package](docs/demos/demo_publish_matrix.png)

```bash
framecraft publish --video film.mp4 --platforms all --meta examples/publish_meta.json
```

### Manuals for AI agents

| Skill | For |
|---|---|
| [zero-to-publish](skills/zero-to-publish/SKILL.md) | Brief to upload package |
| [cloud-video-production](skills/cloud-video-production/SKILL.md) | Choosing a backend, sending jobs, scheduling, assembly |
| [threejs-shader-motion](skills/threejs-shader-motion/SKILL.md) | Three.js, GLB, Manim, Remotion |
| [image-keyframe-craft](skills/image-keyframe-craft/SKILL.md) | Making and fixing start and end frames |
| [audio-mastering-vqa](skills/audio-mastering-vqa/SKILL.md) | Loudness and technical checks |
| [viral-retention-eval](skills/viral-retention-eval/SKILL.md) | Retention structure and A/B tests |

## Zero to publish in 8 steps

One command runs all eight. Each step says what you do and what you can check.

```bash
framecraft autopilot --topic "How rivers bend" --out out/rivers
framecraft autopilot examples/brief.json --out out/orbit
```

1. **Storyboard and two hooks.** Copy `examples/brief.json`. Write `picture` and `cause` for each shot. Both hooks need the same length; change one thing between them. With `--topic` a neutral storyboard is filled in, and `--llm` lets a local model write the shots. Result: `storyboard.json`.
2. **Schedule and budget.** The critical path, the lanes and the credits are planned. A plan above `budget_credits` stops here. Times are planning values.
3. **Engines and shots.** `kind` is `fx`, `scene3d` or `video`; `engine: "auto"` takes the first engine that accepts the job. CPU engines render at once. Others need `--submit`. If a clip is missing, the run ends with `WAITING` and names the file. Put it there and run the same command again.
4. **Look.** Per shot: `card`, `card_position`, `card_style` (`edge_band`, `clean_shadow`, `box`), `card_motion` (`rise`), `enter` (`cut`, `punch`, `dip`).
5. **Sound.** Give your mix in `audio`, or a placeholder score with a hit on every cut is made. The master is set to -14 LUFS and measured after AAC encoding.
6. **Quality gates.** Both films are measured: format, black, duplicate and static frames, frozen background, loudness, true peak, mono, hook motion, rhythm, sync, contrast of three layers. Look at `report_A.png`.
7. **Rules and red team.** Titles, cards and every platform text go through your YAML rules. The rule file is tested against its own evasion cases.
8. **Package or publish.** The default ends with `HOLD`: package ready, nothing sent. Watch the film at full size, then repeat with `--approve-publish` if you want to send it.

Exit codes: 0 for HOLD or PASS, 2 for WAITING, 1 for FAIL. Any stage that does not pass stops the run.

Fields of a shot that are not in the example: `engine`, `start` and `end` (keyframes), `source` (a finished clip), `job` (other job fields such as `width` or `num_frames`), `estimate_s`.

## Publishing

```bash
framecraft publish --video film.mp4 --platforms youtube_shorts,tiktok,instagram_reels --meta meta.json --dry-run
framecraft publish --video film.mp4 --platforms youtube_shorts,tiktok,instagram_reels --meta meta.json --approve-publish
```

| Platform | Profile | When approved | Environment variables |
|---|---|---|---|
| `youtube_shorts` | 60 s, 9:16 | YouTube Data API v3 | `FRAMECRAFT_YOUTUBE_TOKEN` |
| `tiktok` | 600 s, 9:16 | Content Posting API v2, inbox draft or direct post | `FRAMECRAFT_TIKTOK_TOKEN` |
| `instagram_reels` | 3 to 90 s, 9:16 | Instagram Graph API, always public | `FRAMECRAFT_INSTAGRAM_TOKEN`, `FRAMECRAFT_INSTAGRAM_USER_ID` |
| `x_video` | 140 s, 9:16 | X API v2, always public | `FRAMECRAFT_X_TOKEN` |
| `bilibili` | 600 s, 9:16 | Package for upload by hand | none |
| `xiaohongshu_douyin` | 300 s, 9:16 | Package for upload by hand | none |

Fields of `meta.json`:

| Field | Default | Meaning |
|---|---|---|
| `title`, `description`, `tags` | title is required | Text of the post; tags become hashtags |
| `language`, `localizations` | `en` | Other languages; YouTube receives them, every `post.md` lists them |
| `overrides` | none | Other text for one platform |
| `chapters` | none | Time stamps, `at_s` and `text` |
| `cover_s` | 0 | Cover frame in seconds |
| `privacy` | `private` | `private`, `unlisted` or `public`. Instagram and X need `public` |
| `mode` | `draft` | TikTok only: `draft` or `direct` |
| `made_with_ai`, `made_for_kids`, `paid_partnership`, `own_brand` | true, then false | Disclosures. Set them to what is true for your film |

- Nothing is sent without `--approve-publish`, a token and passed checks. Without a token you still get the package.
- You obtain the OAuth token yourself, from your own app on each platform. FrameCraft does not log in, store or refresh tokens, and has no way around a login or CAPTCHA.
- Platforms may limit new apps: TikTok allows only private posts before its audit, and Google may lock uploads of unverified projects to private.
- `receipt.json` in the package stops a second post. Status `unknown` means the connection broke after the last request: check the account first.
- **The four API flows are tested against fake servers built from the official documents. They have not been used with a live account yet.** Start with a private or draft post.

## Backends

| Backend | Runs | Local GPU | `submit()` | You provide |
|---|---|---|---|---|
| `flow` | cloud | no | Checks spacing, mutex, frame hashes and credits, then sends once through your `FlowTransport` | A `FlowTransport`; Flow has no public API |
| `colab` | cloud | no | Writes a filled-in `.ipynb`; upload to Drive, Run all | A Google account |
| `comfy_remote` | cloud or own server | no | Uploads frames, runs the workflow, downloads PNG frames, encodes | An https endpoint |
| `comfy_local` | this machine | yes | Same, and refuses to queue behind other people's jobs | A running ComfyUI with models |
| `diffusers_local` | this machine | recommended; `offload: cpu` works without one but is very slow | Runs Wan 2.1, LTX-Video, HunyuanVideo or CogVideoX in its own process | torch, diffusers |
| `blender_local` | this machine | optional, CPU by default | Same scene script as the Colab notebook; resumes after an interruption | Blender |
| `threejs` | local CPU | no | Deterministic Three.js / GLSL, loads GLB | Chromium |
| `procedural` | local CPU | no | Nebula, caustics, ribbons and point networks in NumPy | nothing more |
| `manim` | local CPU | no | Bars, line, steps and formula animation with an exact frame count | manim; formulas also need LaTeX |
| Remotion template | local CPU | no | React project on the same shaders | Node.js; license in [NOTICE.md](NOTICE.md) |
| `local_llm_router` | this machine | optional | Script drafts and copy pre-checks on llama.cpp, Ollama or vLLM | A running server |

```bash
framecraft backends                            # what is ready here
framecraft plan blender_local examples/job_scene3d.json
framecraft copy commercial_brand --text "copy to check"
framecraft retention --matrix examples/hook_axes.json
```

- `plan` is offline and free, and reports every problem at once. Only `submit` renders or spends credits.
- 3D jobs move between `colab` and `blender_local`, and Wan or FLUX jobs between `colab`, `comfy_remote` and `comfy_local`, with the same job JSON.
- `params.engine` selects the ComfyUI video engine: `wan` (default), `ltx`, or `cogvideox` (needs `ComfyUI-CogVideoXWrapper`). `params.files` sets other model file names.
- Rule presets: `general_creative`, `commercial_brand`, `short_drama`, `documentary`, `tech_explainer`, in `framecraft/qa/rules/presets/`. Copy one to start your own.
- Flow defaults (`FlowPolicy`, adjustable) were observed on one account and are not a vendor promise.
- Optional: `pip install -e ".[manim]"`, `pip install -e ".[diffusers]"`.

## Compared with other projects

These projects are strong at what they were built for, and FrameCraft runs several of them. Full table and sources: [docs/COMPARISON.md](docs/COMPARISON.md).

| Project | Best at | Pick FrameCraft when you also need |
|---|---|---|
| ComfyUI | Widest choice of models, visual node graphs | One plan over cloud, local and code engines, and gates on the finished film |
| Remotion | Video as React components, precise layout | Generated footage in the same film, measured contrast and sound |
| MoneyPrinterTurbo | Topic to narrated stock-footage short, simple web UI, own posting option | Your own shots and 3D, hard gates, an approval step |
| ShortGPT | Scripted shorts and dubbing with voices | The same, and frame-exact assembly |
| Manim | Mathematical animation | Manim scenes as shots of a larger film |
| Three.js | Real-time 3D in the browser | Deterministic frames, sound and packaging |

FrameCraft has no graphical editor, no built-in voice-over and a much smaller community.

## Environment variables

All optional: `FRAMECRAFT_FFMPEG`, `FRAMECRAFT_FFPROBE`, `FRAMECRAFT_CHROMIUM`, `FRAMECRAFT_FONT`, `FRAMECRAFT_COMFY_URL`, `FRAMECRAFT_COMFY_TOKEN`, `FRAMECRAFT_COMFY_LOCAL_URL`, `FRAMECRAFT_BLENDER`, `FRAMECRAFT_DIFFUSERS_PYTHON`, `FRAMECRAFT_MANIM_PYTHON`, `FRAMECRAFT_LLM_ROUTES`, and the publishing tokens above.

## Tests and safety

```bash
pytest
ruff check .
python tools/privacy_scan.py        # files, names, git history, archives in dist
```

- Tests check the interface to outside tools and platforms with fake servers and programs. They download no model, spend no credits and post nothing.
- Remote endpoints must use https, redirects are not followed, and tokens come from environment variables only.
- No rule match does not mean legal approval, and a passed gate does not mean the film is good. Review before publishing.
- Put your own client or project names in the git-ignored `.privacy_terms.local`.

## Limits

- The frozen background check cannot tell a still picture from a real locked-off camera. For such shots use `framecraft vqa --max-frozen-bg 0`. It does not judge plain, untextured borders.
- Contrast is measured once a card has settled, not during its entry motion.
- Three.js loads self-contained GLB files only: no Draco, KTX2 or model animation.
- Cut detection misses dissolves; provide a timeline.
- The scheduler is a heuristic and may not find the shortest plan.
- Identical pixels for the same spec and frame hold on one machine. Another font or Chromium version can change them.

## License

MIT. Third-party terms are in [NOTICE.md](NOTICE.md). Changes: [CHANGELOG.md](CHANGELOG.md).
