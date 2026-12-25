# Comparison / 比較

Checked in December 2026 against each project's public page. Features change fast; read the project's own documents before you decide.

核對時間為 2026 年 12 月，依據各專案公開頁面。功能更新很快，決定前請看原專案文件。

## English

Yes: part of the project. Partly: possible with limits, a plug-in or your own code. No: not found in its public documentation.

| | FrameCraft | ComfyUI | Remotion | MoneyPrinterTurbo | ShortGPT | Manim | Three.js |
|---|---|---|---|---|---|---|---|
| Built for | Orchestrating and checking a film | Running generative models as node graphs | Video in React | Narrated shorts from a topic | Automated shorts and dubbing | Mathematical animation | 3D in the browser |
| License | MIT | GPL-3.0 | Own license, paid for larger companies | MIT | MIT | MIT | MIT |
| Generative video models | Through ComfyUI (any exported workflow), SwarmUI, generic cloud `http_job` (Modal/Replicate/fal/RunPod with `--max-usd` lock), Diffusers, Colab, Flow, fal.ai | **Yes, the widest choice** | No | Partly, through services | No | No | No |
| Programmatic motion | Yes: Three.js, NumPy, Manim, Tella-style `screen` composer (audio-preserving, -14 LUFS) | Partly, custom nodes | **Yes, its core** | No | No | **Yes, its core** | **Yes, its core** |
| Graphical interface | Local Studio: films, reports, single-shot reroll (HOLD), 12-gate benchmark panel | **Yes** | Yes, Studio | **Yes, web UI** | Yes, web UI | No | Editor for scenes |
| Voice-over, localization and subtitles | Yes: word-timed captions, ducking, `framecraft voice install`, isochronous `localize` (`atempo` clamped [0.85, 1.25]) | Partly, by model or node | Partly, your code | **Yes** | **Yes** | Partly, plug-in | No |
| Whole film from a subject | Partly: command line, your own model; facts need a person | No | No | **Yes** | **Yes** | No | No |
| Stock footage search | Yes: Pexels and Pixabay, licence on record | No | No | **Yes** | Yes | No | No |
| Schedule and credit budget over several engines | Yes | No, one queue | No | No | No | No | No |
| Hard gate on the finished film: frozen background, WCAG, loudness, mono, face-card occlusion, lip-sync | Yes (streaming 1024-frame QA bus, 12 benchmark gates, CPU `lip-sync` check; projections always UNVERIFIED) | No | No | No | No | No | No |
| Asset rights recorded and checked before posting | Yes, as declared by you | No | No | No | No | No | No |
| Copy rules with red-team cases | Yes | No | No | No | No | No | No |
| Posting to platforms | Yes, 4 APIs (+ opt-in `youtube_longform` 16:9), 2 packages and an optional Postiz bridge, approval needed; not yet used with a live account | No | No | **Yes, one click** | No | No | No |
| Clips from a long film, 9:16 with a face kept in view, cuts on the beat | Yes: clip-first `longform repurpose`, rules and measurements, no language model | Partly, custom nodes | Partly, your code | No | No | No | No |
| Reading platform statistics, A against B, empirical target calibration | Yes, from exported files (`calibrate` requires n >= 20, views >= 1000) | No | No | No | No | No | No |
| Community and examples | Small, new | **Very large** | **Large** | **Large** | Medium | **Large** | **Very large** |

### Which one to pick

- **ComfyUI**: you explore models and build graphs by eye. FrameCraft sends jobs to it.
- **Remotion**: your film is layout, data and text, and your team writes React. FrameCraft ships a template for it.
- **MoneyPrinterTurbo**: you want a narrated stock-footage short today, with a web page and few decisions. It is faster to start than FrameCraft.
- **ShortGPT**: you want scripted shorts or dubbing with many voices.
- **Manim**: you explain mathematics. FrameCraft runs it as a backend.
- **Three.js**: you need interactive 3D. FrameCraft uses it to render fixed frames.
- **FrameCraft**: a film mixes several of these, must pass the same measured checks every time, and nobody may publish by accident. You accept a command line and JSON.

### What FrameCraft adds

One job format over cloud, local and code engines; one plan with a budget; frame-exact assembly; gates that measure the encoded film; and a publishing step that is off until a person approves. Each part is small and has tests. None of them is a new model, and none of them makes a film popular.

## 繁體中文

是：專案內建。部分：有限制、需外掛或自己寫程式。否：公開文件中沒有找到。

| | FrameCraft | ComfyUI | Remotion | MoneyPrinterTurbo | ShortGPT | Manim | Three.js |
|---|---|---|---|---|---|---|---|
| 主要用途 | 編排與檢查整支影片 | 以節點圖執行生成模型 | 用 React 寫影片 | 主題變成旁白短片 | 自動短片與配音 | 數學動畫 | 瀏覽器 3D |
| 授權 | MIT | GPL-3.0 | 自訂授權，較大公司需付費 | MIT | MIT | MIT | MIT |
| 生成式影片模型 | 經 ComfyUI（任何匯出的工作流）、SwarmUI、通用雲端 `http_job`（Modal／Replicate／fal／RunPod 含 `--max-usd` 預算鎖）、Diffusers、Colab、Flow、fal.ai | **是，選擇最廣** | 否 | 部分，經外部服務 | 否 | 否 | 否 |
| 程式化動態 | 是：Three.js、NumPy、Manim、Tella 風格保留音軌 `screen` 錄屏包裝（-14 LUFS） | 部分，自訂節點 | **是，核心功能** | 否 | 否 | **是，核心功能** | **是，核心功能** |
| 圖形介面 | 本機 Studio：看片、報告、單鏡重抽（HOLD）、12 閘門基準診斷面板 | **是** | 是，Studio | **是，網頁介面** | 是，網頁介面 | 否 | 有場景編輯器 |
| 旁白、多語配音與字幕 | 是：逐詞字幕與壓低、`framecraft voice install`、等時 `localize`（`atempo` 夾限 [0.85, 1.25]） | 部分，視模型或節點 | 部分，自己寫 | **是** | **是** | 部分，外掛 | 否 |
| 由主題產生整支影片 | 部分：命令列、用你自己的模型，事實需人工檢查 | 否 | 否 | **是** | **是** | 否 | 否 |
| 素材庫搜尋 | 是：Pexels 與 Pixabay，並記錄授權 | 否 | 否 | **是** | 是 | 否 | 否 |
| 跨引擎排程與點數預算 | 是 | 否，單一佇列 | 否 | 否 | 否 | 否 | 否 |
| 成片硬閘：凍結背景、WCAG、響度、單聲道、字卡壓臉、口型同步 | 是（1024 幀串流 QA、12 條基準硬閘、純 CPU `lip-sync` 檢查；預估一律維持 UNVERIFIED） | 否 | 否 | 否 | 否 | 否 | 否 |
| 發布前記錄並檢查素材權利 | 是，依你的申報 | 否 | 否 | 否 | 否 | 否 | 否 |
| 文案規則與紅隊案例 | 是 | 否 | 否 | 否 | 否 | 否 | 否 |
| 發佈到平台 | 是，4 個 API（含選用 16:9 `youtube_longform`）、2 種上傳包，另可選用 Postiz 橋接，需核准；尚未用真實帳號發布過 | 否 | 否 | **是，一鍵** | 否 | 否 | 否 |
| 長片切條、9:16 保留人臉、切點對拍 | 是：先切再重構 `longform repurpose`，以規則與量測，不用語言模型 | 部分，自訂節點 | 部分，自己寫 | 否 | 否 | 否 | 否 |
| 讀取平台數據、比較 A 與 B、實投目標校準 | 是，讀匯出檔（`calibrate` 須 n >= 20 且單支 >= 1000 觀看） | 否 | 否 | 否 | 否 | 否 | 否 |
| 社群與範例 | 小、剛起步 | **非常大** | **大** | **大** | 中 | **大** | **非常大** |

### 怎麼選

- **ComfyUI**：想試各種模型、用眼睛接節點。FrameCraft 可以把工作送給它。
- **Remotion**：影片以版面、數據、文字為主，團隊寫 React。FrameCraft 附有它的範本。
- **MoneyPrinterTurbo**：今天就要一支素材庫旁白短片，想用網頁、少做決定。它比 FrameCraft 更快上手。
- **ShortGPT**：要腳本化短片或多語配音。
- **Manim**：講解數學。FrameCraft 把它當後端。
- **Three.js**：要互動式 3D。FrameCraft 用它算固定幀。
- **FrameCraft**：一支影片混用上述幾種，每次都要過同一套量測，而且不能有人誤發。你能接受命令列與 JSON。

### FrameCraft 多做了什麼

雲端、本機、程式化引擎共用一份工作格式；一份含預算的計畫；逐幀精確組裝；量測編碼後成片的閘門；以及預設關閉、要人核准的發佈步驟。每一塊都小且有測試。其中沒有新模型，也沒有任何一塊能讓影片爆紅。

## Sources / 來源

- ComfyUI: https://github.com/comfyanonymous/ComfyUI
- Remotion: https://github.com/remotion-dev/remotion and https://www.remotion.dev/license
- MoneyPrinterTurbo: https://github.com/harry0703/MoneyPrinterTurbo
- ShortGPT: https://github.com/RayVentura/ShortGPT
- Manim Community: https://github.com/ManimCommunity/manim
- Three.js: https://github.com/mrdoob/three.js

- Pexels: https://www.pexels.com/api/documentation/ and https://www.pexels.com/license/
- Pixabay: https://pixabay.com/api/docs/ and https://pixabay.com/service/license-summary/

Platform limits used by `framecraft publish` / 發佈器採用的平台規格：

- https://developers.google.com/youtube/v3/docs/videos
- https://developers.tiktok.com/doc/content-posting-api-reference-direct-post
- https://developers.facebook.com/docs/instagram-platform/instagram-graph-api/reference/ig-user/media
- https://docs.x.com/x-api/media/quickstart/media-upload-chunked
- https://docs.postiz.com/public-api
- https://open.bilibili.com and https://open.douyin.com
