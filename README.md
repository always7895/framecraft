# FrameCraft

跨領域影音製作引擎：雲端、本機、程式化後端共用同一份工作規格，再排程、檢查、組裝成逐幀精確的母帶。電影、廣告、短劇、科技解說、紀實、3D 產品、音樂視覺、教育動畫都適用。不強制需要本機顯示卡。

A video production engine for any genre. Cloud, local and programmatic backends share one job format, then the result is scheduled, checked and assembled into a frame-exact master. Film, commercials, short drama, tech explainers, documentary, 3D products, music visuals and education. No local GPU is required.

```mermaid
flowchart LR
  L[Local LLM router<br>drafts, pre-checks] -.advice.-> S
  Y[YAML rule presets] --> S[SeriesBible / EpisodeSpec / ShotSpec]
  S --> D[CPM-DAG scheduler]
  D --> C1[Cloud<br>Flow, Colab, remote ComfyUI]
  D --> C2[Local<br>ComfyUI, Diffusers, Blender]
  D --> C3[Programmatic, CPU<br>Three.js / GLSL, Manim, Remotion]
  C1 & C2 & C3 --> A[Master assembler<br>frame conservation, measured contrast]
  A --> Q[VQA gate<br>static, black, duplicate, loudness]
  A --> R[Retention gate<br>hook, rhythm, sync, A/B matrix]
```

[繁體中文](#繁體中文) | [English](#english)

---

## 繁體中文

### 快速開始

需要 Python 3.11 以上與 FFmpeg。

```bash
pip install -e ".[dev,render]"
playwright install chromium                    # 只有 Three.js 算圖需要
framecraft backends                            # 列出後端與本機是否可用
framecraft fx examples/fx_scene.json --out fx.mp4
framecraft plan blender_local examples/job_scene3d.json
```

`plan` 完全離線、不花點數，並一次列出所有問題；`submit` 才會真的算圖或花點數。每個工具都可加 `--help`。

選用：`pip install -e ".[manim]"`、`pip install -e ".[diffusers]"`。

### 後端總表

| 後端 | 在哪裡跑 | 本機顯卡 | `submit()` 做什麼 | 你要準備 |
|---|---|---|---|---|
| `flow` | 雲端 | 不需要 | 檢查間隔、互斥、首尾幀雜湊與點數後，經你的 `FlowTransport` 送出一次 | `FlowTransport` 實作；Flow 沒有公開 API |
| `colab` | 雲端 | 不需要 | 寫出填好參數的 `.ipynb`，放上 Drive 後 Run all | Google 帳號 |
| `comfy_remote` | 雲端或自有主機 | 不需要 | 上傳首尾幀、送工作流、取回 PNG、編碼 | https 端點 |
| `comfy_local` | 本機 | 需要 | 同上；佇列有別人的工作時拒絕插隊 | 執行中的 ComfyUI 與模型 |
| `diffusers_local` | 本機 | 建議；`offload: cpu` 可不用但很慢 | 獨立行程執行 Wan 2.1、LTX-Video、HunyuanVideo、CogVideoX | torch、diffusers |
| `blender_local` | 本機 | 選用，預設 CPU | 與 Colab 筆記本同一份場景腳本；中斷可續算 | Blender |
| `threejs` | 本機 CPU | 不需要 | 確定性 Three.js / GLSL，可載入 GLB | Chromium |
| `manim` | 本機 CPU | 不需要 | 長條、折線、步驟、公式動畫，幀數精確 | manim；公式另需 LaTeX |
| Remotion 範本 | 本機 CPU | 不需要 | 與 Three.js 共用 shader 的 React 專案 | Node.js；授權見 [NOTICE.md](NOTICE.md) |
| `local_llm_router` | 本機 | 選用 | llama.cpp、Ollama、vLLM 的劇本草稿與文案預檢 | 執行中的伺服器 |

雲端與本機切換：3D 工作在 `colab` 與 `blender_local` 之間、Wan 或 FLUX 工作在 `colab`、`comfy_remote`、`comfy_local` 之間，同一份 job JSON 不必改。

ComfyUI 影片引擎用 `params.engine` 選：`wan`（預設）、`ltx`、`cogvideox`（需另裝 `ComfyUI-CogVideoXWrapper` 自訂節點）。模型檔名不同時用 `params.files` 指定。

### 檢查與組裝

```bash
framecraft copy commercial_brand --text "要檢查的文案"
framecraft assemble timeline.json --out master.mp4
framecraft vqa master.mp4
framecraft retention master.mp4 --timeline timeline.json
framecraft retention --matrix examples/hook_axes.json
```

- 規則包：`general_creative`、`commercial_brand`、`short_drama`、`documentary`、`tech_explainer`，在 `framecraft/qa/rules/presets/`。複製一份就能改成自己的。
- 留存閘門：量前 2 秒動態密度、超過 1.0 秒的靜止段、鏡長變異、切點與聲音對拍、上中下三層字卡在成片上的實測對比（4.5 以上）。
- **觀看數與留存率預估一律是 `UNVERIFIED`。** 閘門只量結構，門檻是編輯經驗值，沒有用平台數據校準。只有真實受眾測試能證明效果。

### Skills

給 AI 代理用的精簡操作手冊，每份都直接對應可執行指令：

| Skill | 用途 |
|---|---|
| [cloud-video-production](skills/cloud-video-production/SKILL.md) | 選後端、送件、排程、組裝 |
| [threejs-shader-motion](skills/threejs-shader-motion/SKILL.md) | Three.js、GLB、Manim、Remotion |
| [image-keyframe-craft](skills/image-keyframe-craft/SKILL.md) | 首尾幀製作與除錯 |
| [audio-mastering-vqa](skills/audio-mastering-vqa/SKILL.md) | 響度母帶與技術檢查 |
| [viral-retention-eval](skills/viral-retention-eval/SKILL.md) | 留存結構與 A/B 測試 |

### 環境變數（都可省略）

`FRAMECRAFT_FFMPEG`、`FRAMECRAFT_FFPROBE`、`FRAMECRAFT_CHROMIUM`、`FRAMECRAFT_FONT`、`FRAMECRAFT_COMFY_URL`、`FRAMECRAFT_COMFY_TOKEN`、`FRAMECRAFT_COMFY_LOCAL_URL`、`FRAMECRAFT_BLENDER`、`FRAMECRAFT_DIFFUSERS_PYTHON`、`FRAMECRAFT_MANIM_PYTHON`、`FRAMECRAFT_LLM_ROUTES`。

### 測試與安全紅線

```bash
pytest
ruff check .
python tools/privacy_scan.py        # 檔案、檔名、git 歷史、dist 壓縮包
```

- 測試用假伺服器與假程式驗證外部工具的介面，不會下載模型，也不會花點數。CI 不跑真實的模型生成。
- 不提供繞過登入、CAPTCHA 或服務限制的功能。
- 遠端端點強制 https，轉址不跟隨，權杖只從環境變數讀取。
- 規則沒命中不等於合法，閘門通過不等於好看。發布前仍要人工審查。
- 自己的客戶或專案名稱寫進不入庫的 `.privacy_terms.local`。

### 限制

- Three.js 只支援自含的 GLB，不支援 Draco、KTX2 與模型動畫。
- 切點自動偵測抓不到溶接；請提供 timeline。
- 排程是啟發式，不保證最短。
- 同規格同幀像素相同只在同一台機器上保證；字型或 Chromium 版本不同可能有差異。

---

## English

### Quick start

Needs Python 3.11+ and FFmpeg.

```bash
pip install -e ".[dev,render]"
playwright install chromium                    # only for Three.js rendering
framecraft backends                            # list backends and what is ready here
framecraft fx examples/fx_scene.json --out fx.mp4
framecraft plan blender_local examples/job_scene3d.json
```

`plan` is offline and free, and reports every problem at once. Only `submit` renders or spends credits. Every tool has `--help`.

Optional: `pip install -e ".[manim]"`, `pip install -e ".[diffusers]"`.

From Python:

```python
from pathlib import Path
from framecraft.backends import JobSpec, StartEndFrameSpec
from framecraft.backends.colab import ColabBackend

job = JobSpec(id="shot-01", project="demo", kind="video", prompt="Steam rises from a cup, locked camera",
              width=720, height=1280, fps=16, num_frames=81, frames=StartEndFrameSpec.lock("start.png", "end.png"))
print(ColabBackend(Path("jobs")).submit(job).metadata["next"])
```

### Backends

| Backend | Runs | Local GPU | `submit()` | You provide |
|---|---|---|---|---|
| `flow` | cloud | no | Checks spacing, mutex, frame hashes and credits, then sends once through your `FlowTransport` | A `FlowTransport`; Flow has no public API |
| `colab` | cloud | no | Writes a filled-in `.ipynb`; upload to Drive, Run all | A Google account |
| `comfy_remote` | cloud or own server | no | Uploads frames, runs the workflow, downloads PNG frames, encodes | An https endpoint |
| `comfy_local` | this machine | yes | Same, and refuses to queue behind other people's jobs | A running ComfyUI with models |
| `diffusers_local` | this machine | recommended; `offload: cpu` works without one but is very slow | Runs Wan 2.1, LTX-Video, HunyuanVideo or CogVideoX in its own process | torch, diffusers |
| `blender_local` | this machine | optional, CPU by default | Same scene script as the Colab notebook; resumes after an interruption | Blender |
| `threejs` | local CPU | no | Deterministic Three.js / GLSL, loads GLB | Chromium |
| `manim` | local CPU | no | Bars, line, steps and formula animation with an exact frame count | manim; formulas also need LaTeX |
| Remotion template | local CPU | no | React project on the same shaders | Node.js; license in [NOTICE.md](NOTICE.md) |
| `local_llm_router` | this machine | optional | Script drafts and copy pre-checks on llama.cpp, Ollama or vLLM | A running server |

Switching between cloud and local: 3D jobs move between `colab` and `blender_local`, and Wan or FLUX jobs between `colab`, `comfy_remote` and `comfy_local`, with the same job JSON.

`params.engine` selects the ComfyUI video engine: `wan` (default), `ltx`, or `cogvideox` (needs the custom nodes `ComfyUI-CogVideoXWrapper`). Use `params.files` if your model files have other names.

Flow defaults (`FlowPolicy`, adjustable) were observed on one account and are not a vendor promise.

### Checks and assembly

```bash
framecraft copy commercial_brand --text "copy to check"
framecraft assemble timeline.json --out master.mp4
framecraft vqa master.mp4
framecraft retention master.mp4 --timeline timeline.json
framecraft retention --matrix examples/hook_axes.json
```

- Rule presets: `general_creative`, `commercial_brand`, `short_drama`, `documentary`, `tech_explainer`, in `framecraft/qa/rules/presets/`. Copy one to start your own.
- The retention gate measures motion density in the first 2 seconds, static runs over 1.0 s, shot length variation, cuts that land on a sound, and the contrast of top, center and bottom cards on the finished film (4.5 or better).
- **View and retention forecasts are always `UNVERIFIED`.** The gate measures structure. Its thresholds are editorial starting points, not fitted to platform data. Only a test with a live audience can show an effect.

### Skills

Short manuals for AI agents, each tied to commands that run:

| Skill | For |
|---|---|
| [cloud-video-production](skills/cloud-video-production/SKILL.md) | Choosing a backend, sending jobs, scheduling, assembly |
| [threejs-shader-motion](skills/threejs-shader-motion/SKILL.md) | Three.js, GLB, Manim, Remotion |
| [image-keyframe-craft](skills/image-keyframe-craft/SKILL.md) | Making and fixing start and end frames |
| [audio-mastering-vqa](skills/audio-mastering-vqa/SKILL.md) | Loudness and technical checks |
| [viral-retention-eval](skills/viral-retention-eval/SKILL.md) | Retention structure and A/B tests |

### Environment variables (all optional)

`FRAMECRAFT_FFMPEG`, `FRAMECRAFT_FFPROBE`, `FRAMECRAFT_CHROMIUM`, `FRAMECRAFT_FONT`, `FRAMECRAFT_COMFY_URL`, `FRAMECRAFT_COMFY_TOKEN`, `FRAMECRAFT_COMFY_LOCAL_URL`, `FRAMECRAFT_BLENDER`, `FRAMECRAFT_DIFFUSERS_PYTHON`, `FRAMECRAFT_MANIM_PYTHON`, `FRAMECRAFT_LLM_ROUTES`.

### Tests and safety

```bash
pytest
ruff check .
python tools/privacy_scan.py        # files, names, git history, archives in dist
```

- Tests check the interface to outside tools with fake servers and programs. They download no model and spend no credits. CI does not run real model generation.
- There are no features for bypassing logins, CAPTCHAs or service limits.
- Remote endpoints must use https, redirects are not followed, and tokens come from environment variables only.
- No rule match does not mean legal approval, and a passed gate does not mean the film is good. Review before publishing.
- Put your own client or project names in the git-ignored `.privacy_terms.local`.

### Limits

- Three.js loads self-contained GLB files only: no Draco, KTX2 or model animation.
- Cut detection misses dissolves; provide a timeline.
- The scheduler is a heuristic and may not find the shortest plan.
- Identical pixels for the same spec and frame hold on one machine. Another font or Chromium version can change them.

## License

MIT. Third-party terms are in [NOTICE.md](NOTICE.md).
