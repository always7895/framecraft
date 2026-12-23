# Changelog

## 繁體中文

### v1.1.0

新增

- `framecraft autopilot`：從企劃到發布包的八階段管線，含兩組開場鉤子、排程與預算、引擎路由、視覺、聲音母帶、品質硬閘、規則與發布。`--demo` 離線、純 CPU，產出兩支可播放的 9:16 影片、視覺報告與發布包。
- `framecraft publish`：六個平台的規格檢查與發布包。YouTube Shorts、TikTok、Instagram Reels、X 可經官方 API 送出；Bilibili 與小紅書／抖音只產出手動上傳包。預設只檢查，不送出。
- 凍結背景偵測 `detect_frozen_background`：主體在動、背景卻是靜止圖時判定失敗，並容許 4 幀以內的編碼脈衝。
- 字卡襯底 `edge_band`（電影漸層）與 `clean_shadow`（貼字光暈）、`rise` 動態、`punch` 與 `dip` 轉場。
- `procedural` 後端：用 NumPy 繪製星雲、水光、光帶、點網絡，不需瀏覽器。
- 聲音母帶（AAC 編碼後量測）、視覺報告 PNG、`docs/demos/` 示範圖與產生腳本、第六組 Skill。

變更

- 凍結背景檢查預設開啟，上限 1 秒。真的固定機位鏡頭請用 `framecraft vqa --max-frozen-bg 0`，v1.0.x 能過的影片可能因此失敗。
- README 拆成英文與繁體中文兩份。

修正

- 字卡求解器與成片閘門量測的像素範圍不同，背景有小亮點時可能組裝通過、成片卻不及格。現在共用同一個範圍，並留更大餘裕。

### v1.0.1

- 修正字卡經 H.264 `yuv420p` 壓縮後，對比在部分平台與字型上低於 4.5：編碼前的目標由 4.65 提高到 5.2，襯底會略強；組裝器與成片閘門改為量測同一範圍（含字緣外圈）。
- 襯底全滿仍達不到 5.2 的文字顏色（例如中灰、部分深紅）現在會直接報錯。
- 新增回歸測試：白、金、深色字的上中下三層在編碼後都要有 4.5 以上。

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

### v1.1.0

Added

- `framecraft autopilot`: eight stages from brief to upload package, with two opening hooks, schedule and budget, engine routing, look, sound master, quality gates, rules and publishing. `--demo` runs offline on the CPU and makes two playable 9:16 films, visual reports and a package.
- `framecraft publish`: checks and packages for six platforms. YouTube Shorts, TikTok, Instagram Reels and X can be sent through their official APIs; Bilibili and Xiaohongshu / Douyin get a package for upload by hand. The default is a check that sends nothing.
- Frozen background detection, `detect_frozen_background`: fails a film whose subject moves in front of a still picture, and tolerates encoder pulses of up to 4 frames.
- Text backings `edge_band` (film gradient) and `clean_shadow` (glow along the letters), `rise` motion, `punch` and `dip` transitions.
- `procedural` backend: nebula, caustics, ribbons and point networks in NumPy, without a browser.
- Sound master measured after AAC encoding, visual report PNG, pictures in `docs/demos/` with the script that makes them, and a sixth skill.

Changed

- The frozen background check is on by default with a limit of 1 second. For a real locked-off shot use `framecraft vqa --max-frozen-bg 0`; a film that passed v1.0.x can fail here.
- The README is now two files, English and Traditional Chinese.

Fixed

- The text solver and the finished-film gate measured different pixels, so a small bright spot behind text could pass assembly and fail the gate. Both now use the same area, with more margin.

### v1.0.1

- Fixed card text falling below contrast 4.5 after H.264 `yuv420p` encoding with some platforms and fonts. The target before encoding is now 5.2 instead of 4.65, so backings are slightly stronger. The assembler and the finished-film gate now measure the same area, including the rim around the glyphs.
- Text colors that cannot reach 5.2 even on a solid backing, such as mid gray and some dark reds, now raise an error.
- New regression test: top, center and bottom text in white, gold and dark must stay at 4.5 or better after encoding.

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
