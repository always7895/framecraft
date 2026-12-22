# Changelog

## 繁體中文

### v1.0.0

首次公開版本。

- 後端：`flow`、`colab`、`comfy_remote`、`comfy_local`、`diffusers_local`、`blender_local`、`threejs`、`manim`，以及 Remotion 範本，共用同一份 `JobSpec`。
- ComfyUI 工作流：Wan 2.2、LTX-Video、CogVideoX 首尾幀，FLUX.1 schnell 靜態圖，並可查佇列。
- Three.js 可載入雜湊鎖定的 GLB。
- 本機 LLM 路由：llama.cpp、Ollama、vLLM；模型只能提出疑慮，不能推翻規則。
- 五組規則預設包與紅隊案例。
- 留存結構閘門與 A/B 鉤子矩陣；觀看預估一律標註 `UNVERIFIED`。
- 逐幀守恆組裝、技術檢查、關鍵路徑排程、盲測消融。
- 五組 Skills、單一指令入口 `framecraft`、涵蓋壓縮包的隱私掃描。

## English

### v1.0.0

First public release.

- Backends: `flow`, `colab`, `comfy_remote`, `comfy_local`, `diffusers_local`, `blender_local`, `threejs`, `manim`, and a Remotion template, all on one `JobSpec`.
- ComfyUI workflows: first/last frame with Wan 2.2, LTX-Video and CogVideoX, stills with FLUX.1 schnell, and queue status.
- Three.js loads hash-locked GLB models.
- Local LLM router for llama.cpp, Ollama and vLLM. A model can raise a doubt but cannot overrule a rule.
- Five rule presets with red-team cases.
- Retention structure gate and A/B hook matrix. View forecasts are always marked `UNVERIFIED`.
- Frame-exact assembly, technical checks, critical-path scheduling, blind ablation.
- Five skills, one `framecraft` command, and a privacy scan that also reads release archives.
