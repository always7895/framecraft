# What has been tested, and how / 哪些測過、怎麼測的

## English

| Part | Run in CI | Run on a real machine | Interface or mock tests only |
|---|---|---|---|
| Wheel install, `doctor`, `autopilot --demo` | Ubuntu, Windows, macOS | Windows 11 | |
| `procedural`, assembly, sound master, gates | Ubuntu, Windows, macOS | Windows 11 | |
| `threejs` | Ubuntu, headless Chromium | Windows 11 | |
| Remotion template | Type check only | not recorded | |
| Voice track, ducking, karaoke captions, `.srt` and `.ass` | Ubuntu, Windows, macOS | Windows 11 | |
| Voice from `external`, times from faster-whisper | | Windows 11, short English and Chinese lines | Stand-ins |
| Voice from `kokoro` | | not recorded | Stand-in package |
| `manim`, `blender_local`, `diffusers_local` | | not recorded | Stand-in programs |
| `comfy_remote`, `comfy_local`, `custom`, `local_llm_router` | | not recorded | Fake servers |
| `--topic`, Pexels, Pixabay | | not recorded | Fake servers; never used with a real key |
| `framecraft mcp` | Ubuntu, Windows, macOS | Windows 11, as a process over stdio; not recorded inside a desktop client | |
| `Dockerfile` | Ubuntu: build, `doctor`, demo | not recorded | |
| `--memory-profile low`, 60 s at 1080x1920 | Ubuntu: container with 3 GB, chosen by `auto` and by hand; new in v1.3.1, no run on record yet | Windows 11, process tree limited to 3 GiB, by hand | |
| `framecraft skills install` from the wheel | Ubuntu, Windows, macOS | Windows 11 | |
| `.github/workflows/publish.yml` | | never run; the PyPI project is not open yet | Structure is checked |
| `notebooks/framecraft_colab.ipynb` | | not recorded | Format and commands are checked, not executed in Colab |
| `colab` | | not recorded | Notebook is written and checked, not executed |
| `flow` | | not recorded | Fake transport; Flow has no public API |
| `youtube_shorts`, `tiktok`, `instagram_reels`, `x_video` | | never used with a live account | 4 official APIs, mock tests pass |
| `bilibili`, `xiaohongshu_douyin` | | upload is your own manual step | 2 offline packages for creators |
| `clip`, `reframe`, `beatsync`, `covers`, `analytics` | Ubuntu, Windows, macOS | Windows 11, generated films and sound | |
| `transition`, `look`, `bold_pop`, `FLASH_LIMIT`, `hook-gate`, `hooks`, `compose` | Ubuntu, Windows, macOS; new in v1.4.0, no run on record yet | Windows 11, generated films, FFmpeg 9.0 | |
| `examples/templates/` and the films of the README | Briefs are checked, not rendered | Windows 11: all three pass every gate, reports in `docs/assets/` | |
| `.cube` files of other makers | | not recorded | Tables written by the tests |
| `postiz` | | Never used with a real server | Fake server |
| `trim-silence` | Ubuntu, Windows, macOS; new in v1.4.1, no run on record yet | Windows 11, generated film and tones, 24 and 29.97 fps; no real recording of a voice | |
| `export`: the files | Ubuntu, Windows, macOS; new in v1.4.1, no run on record yet | Windows 11. By hand, once: `.otio` opened by OpenTimelineIO 0.18.1, `.fcpxml` valid under the DTD of version 1.10 | Read back, every cut computed again |
| `export`: import into Premiere Pro | | not recorded | |
| `export`: import into DaVinci Resolve, `.otio` and `.fcpxml` | | not recorded | |
| `export`: import into Final Cut Pro | | not recorded | |
| Source and exporter plugins | Ubuntu, Windows, macOS; new in v1.4.1, no run on record yet | Windows 11 | Small test packages; no `yt-dlp` or CapCut plugin was tried |

"Run in CI" describes what `.github/workflows/ci.yml` does on every push. See the Actions tab for the current result.

## 繁體中文

| 項目 | CI 實跑 | 實機驗證 | 僅介面／mock 測試 |
|---|---|---|---|
| wheel 安裝、`doctor`、`autopilot --demo` | Ubuntu、Windows、macOS | Windows 11 | |
| `procedural`、組裝、聲音母帶、閘門 | Ubuntu、Windows、macOS | Windows 11 | |
| `threejs` | Ubuntu，無介面 Chromium | Windows 11 | |
| Remotion 範本 | 只做型別檢查 | 無紀錄 | |
| 旁白音軌、自動壓低、逐詞字幕、`.srt` 與 `.ass` | Ubuntu、Windows、macOS | Windows 11 | |
| `external` 人聲、faster-whisper 時間 | | Windows 11，中英短句 | 替身 |
| `kokoro` 人聲 | | 無紀錄 | 替身套件 |
| `manim`、`blender_local`、`diffusers_local` | | 無紀錄 | 替身程式 |
| `comfy_remote`、`comfy_local`、`custom`、`local_llm_router` | | 無紀錄 | 假伺服器 |
| `--topic`、Pexels、Pixabay | | 無紀錄 | 假伺服器；從未用真實金鑰執行 |
| `framecraft mcp` | Ubuntu、Windows、macOS | Windows 11，以 stdio 行程實跑；未在桌面客戶端內留下紀錄 | |
| `Dockerfile` | Ubuntu：建置、`doctor`、示範片 | 無紀錄 | |
| `--memory-profile low`，60 秒 1080x1920 | Ubuntu：3 GB 容器，`auto` 與手動各一次；v1.3.1 新增，尚無執行紀錄 | Windows 11，行程樹上限 3 GiB，手動指定 | |
| 從 wheel 執行 `framecraft skills install` | Ubuntu、Windows、macOS | Windows 11 | |
| `.github/workflows/publish.yml` | | 從未執行；PyPI 專案待開通 | 只檢查結構 |
| `notebooks/framecraft_colab.ipynb` | | 無紀錄 | 只檢查格式與指令，未在 Colab 執行 |
| `colab` | | 無紀錄 | 只產生並檢查筆記本，沒有執行 |
| `flow` | | 無紀錄 | 假傳輸層；Flow 沒有公開 API |
| `youtube_shorts`、`tiktok`、`instagram_reels`、`x_video` | | 從未用真實帳號發布 | 4 個官方 API mock 測試通過 |
| `bilibili`、`xiaohongshu_douyin` | | 上傳由你手動完成 | 2 個創作者離線發布包 |
| `clip`、`reframe`、`beatsync`、`covers`、`analytics` | Ubuntu、Windows、macOS | Windows 11，程式產生的影片與聲音 | |
| `transition`、`look`、`bold_pop`、`FLASH_LIMIT`、`hook-gate`、`hooks`、`compose` | Ubuntu、Windows、macOS；v1.4.0 新增，尚無執行紀錄 | Windows 11，程式產生的影片，FFmpeg 9.0 | |
| `examples/templates/` 與 README 展示片 | 只檢查企劃，不算圖 | Windows 11：三支皆通過全部閘門，報告在 `docs/assets/` | |
| 第三方 `.cube` 檔 | | 無紀錄 | 測試自行產生的表格 |
| `postiz` | | 從未連過真實伺服器 | 假伺服器 |
| `trim-silence` | Ubuntu、Windows、macOS；v1.4.1 新增，尚無執行紀錄 | Windows 11，程式產生的影片與純音，24 與 29.97 fps；沒有用過真人錄音 | |
| `export`：檔案本身 | Ubuntu、Windows、macOS；v1.4.1 新增，尚無執行紀錄 | Windows 11。手動一次：`.otio` 由 OpenTimelineIO 0.18.1 開啟，`.fcpxml` 通過 1.10 版 DTD 驗證 | 讀回並重算每個切點 |
| `export`：匯入 Premiere Pro | | 無紀錄（not recorded） | |
| `export`：匯入 DaVinci Resolve，`.otio` 與 `.fcpxml` | | 無紀錄（not recorded） | |
| `export`：匯入 Final Cut Pro | | 無紀錄（not recorded） | |
| 素材來源與匯出格式插件 | Ubuntu、Windows、macOS；v1.4.1 新增，尚無執行紀錄 | Windows 11 | 小型測試套件；沒有試過 `yt-dlp` 或剪映插件 |

「CI 實跑」指 `.github/workflows/ci.yml` 每次推送會做的事，目前結果請看 Actions 分頁。
