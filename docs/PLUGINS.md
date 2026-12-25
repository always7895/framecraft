# Plugins / 插件

## English

A plugin is a Python package that you install next to FrameCraft. It names its classes in entry points, and FrameCraft finds them by itself.

**A plugin is arbitrary code.** It runs with all your rights: it can read your files and environment variables and use the network. FrameCraft does not isolate it, and the rules below bind only authors who keep to them. Install what you trust, and read it first.

### The five groups

| Entry point group | Object | Used by |
|---|---|---|
| `framecraft.backends` | `Backend(...)` from `framecraft.backends.registry`, whose `cls` is a `RenderBackend` | `engine` of a shot |
| `framecraft.tts` | `TTSProvider` class | `provider` of a voice segment |
| `framecraft.publishers` | `SocialPublisher` class | `--platforms` |
| `framecraft.sources` | `MediaSource` class from `framecraft.sources.base` | `fetch` of a shot |
| `framecraft.exporters` | `Exporter` class from `framecraft.export.base` | `framecraft export --to` |

```toml
[project.entry-points."framecraft.sources"]
my-clips = "my_package:MyClips"
[project.entry-points."framecraft.exporters"]
my-format = "my_package:MyFormat"
```

- The name of the entry point has to equal the attribute `name` of the class: letters, digits, `-` and `_`.
- A name that is taken, or that two packages want, is left out. A plugin never replaces something that exists.
- A class is created without arguments, except backends and publishers, which follow their base class.
- `framecraft doctor` lists every plugin with its group, its package and the reason when it is not used.
- The MCP server never runs source plugins, exporters or publishers of plugins.

### Sources

```python
import shutil
from framecraft.sources.base import Download, MediaSource

class MyClips(MediaSource):
    name = "my-clips"

    def fetch(self, ref, folder):
        """ref: text from the brief. folder: empty or from an earlier try. Put one film file into it."""
        clip = shutil.copy(find_it(ref), folder / "clip.mp4")
        return Download(path=clip, source_url="https://...", creator="...", license_id="CC-BY-4.0")
```

```json
{"picture": "...", "cause": "...", "seconds": 3, "fetch": {"plugin": "my-clips", "ref": "harbour-12", "in_s": 4.5}}
```

FrameCraft decodes the file once, keeps it in `sources` of the state folder and converts it like any other clip. Raise `BackendError` with a message for the user; of any other error only the type is shown. `ref` never begins with `-` and has no line breaks. It comes from a brief, which somebody else may have written, so check it all the same.

### Rights: what a source plugin can and cannot do

| The plugin says | Recorded in `provenance.json` | Your `assets` say `allowed` |
|---|---|---|
| `allowed` | `unknown`: a commercial film stops with `RIGHTS_BLOCKED` | cleared |
| `unknown`, or nothing | `unknown`: the same | cleared |
| `forbidden` | `forbidden` | **still `forbidden`** |

A program cannot know what you may do with a clip, so its `allowed` is only kept as a note in `caveat`. An entry with a licence name but without `"commercial_use": "allowed"` clears nothing. What you declare is recorded, not checked: **it is your statement, not a proof of a licence.** This limit covers sources. Statements of engine and voice plugins are recorded as they are.

### Rules for a yt-dlp plugin

FrameCraft contains no downloader and does not recommend one. Whoever writes such a plugin keeps to this:

1. Start the program with a list of arguments and never through a shell. Put `--` before the address, so that it cannot become an option.
2. Always pass `--ignore-config`. A configuration file can hold `--exec`, cookies or a proxy that nobody sees in the brief.
3. Never use `--exec` or any other option that starts programs, and never take options from the brief.
4. Never use `--cookies-from-browser` or `--cookies`: they hand over your logins. What needs a login is not fetched, and a CAPTCHA, payment or copy protection is not worked around.
5. Accept `https` addresses only, one film per call (`--no-playlist`), with a limit on size and time. Write only into the folder you were given.
6. Leave `commercial_use` at `unknown`. A licence field on a website is what the uploader typed. Pass it on as `license_id`; it is a claim, not permission. Say `forbidden` when the page says so.
7. The terms of the site and the law where you live still apply. Fetch your own films, or films you have permission for.

```python
import json, subprocess
from framecraft.backends.base import BackendError
from framecraft.sources.base import Download, MediaSource

class YtDlp(MediaSource):  # a sketch, never run against a site by this project
    name = "ytdlp"

    def fetch(self, ref, folder):
        if not ref.startswith("https://"):
            raise BackendError("give an https address")
        try:
            p = subprocess.run(["yt-dlp", "--ignore-config", "--no-playlist", "--max-filesize", "500M", "--write-info-json", "--merge-output-format", "mp4",
                                "-o", "clip.%(ext)s", "--", ref], cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, timeout=900)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise BackendError(f"yt-dlp did not finish: {type(e).__name__}") from None
        clip, info = folder / "clip.mp4", folder / "clip.info.json"
        if p.returncode or not clip.is_file() or not info.is_file():
            raise BackendError("yt-dlp delivered no clip")
        d = json.loads(info.read_text(encoding="utf-8"))
        return Download(path=clip, source_url=d.get("webpage_url") or "", creator=d.get("uploader") or "", license_id=d.get("license") or "")
```

### Exporters, and CapCut

```python
from framecraft.export.base import Exporter

class MyFormat(Exporter):
    name = "my-format"

    def write(self, edit, folder):
        """Write into folder and return the name of the file or folder that the editing program opens."""

    def lost(self, edit):
        return [{"feature": "...", "detail": "what your format cannot hold"}]
```

`edit` counts in whole frames: `fps`, `width`, `height`, `total_frames`, `shots` (`id`, `first`, `frames`, `trim`, `media`), `stems` (`role`, `media`) and `subtitles`. `media.url` is relative to `folder` and percent-encoded; with `--absolute-paths` it is a `file:` address. Do not make a relative one absolute: it would put a user name into the file. Everything an `Edit` does not hold is already in the report under `lost`; add what your format loses beyond that, and claim nothing more.

CapCut and Jianying have no published project format, so FrameCraft has no exporter for them. Without a plugin: import the clips from `media`, the tracks from `audio` and the `.srt` by hand. A plugin can write a draft folder from `edit` and return its name. Such drafts rest on what others found out about the format; they can break with any update, and newer versions of Jianying encrypt drafts. Say in your plugin which version you tried, write a new draft instead of changing one, and do not get around the encryption.

### Safe Bridge Templates (Flow, Colab, Blender, ComfyUI, SwarmUI)

v2.2.0 ships four zero-secret, zero-personal-path bridge templates in `examples/plugins/`:

| Tool | Template | Security & Delivery Contract |
|---|---|---|
| Google Flow / external transport | [flow_bridge_template.py](../examples/plugins/flow_bridge_template.py) | Accepts `-- job.json`, reads allowlisted fields only, validates keyframe SHA-256, keeps delivery on `HOLD` |
| Remote Colab GPU | [colab_notebook_bridge_template.py](../examples/plugins/colab_notebook_bridge_template.py) | Enforces `FRAMECRAFT_DISABLE_LOCAL_GPU=1` (zero local GPU), auto-cleans temp sessions, verifies downloaded media via `is_media()` + SHA-256 |
| Blender CLI headless | [blender_cli_bridge_template.py](../examples/plugins/blender_cli_bridge_template.py) | Strict `subprocess.run([...], shell=False)` with `--`, extension allowlist (`.json`, `.py`, `.blend`, `.glb`, `.gltf`), workspace sandbox check |
| ComfyUI API workflow | [comfyui_workflow_template.json](../examples/plugins/comfyui_workflow_template.json) | Parameterized bindings (`prompt`, `negative_prompt`, `seed`, `width`, `height`, `steps`, `cfg`), `commercial_use: "unknown"` until declared |

For **SwarmUI** and generic cloud async endpoints (**Modal / Replicate / fal / RunPod**), FrameCraft also includes built-in `swarmui` (`FRAMECRAFT_SWARMUI_URL`) and `http_job` (`FRAMECRAFT_HTTP_JOB_SUBMIT_URL` + mandatory `--max-usd` budget lock, default `0.0`), both routing all HTTP requests through `framecraft/net_guard.py`.

Bridge security checklist:
1. Always pass `--` before `job.json` (and never pass brief strings directly to a shell).
2. Always use `subprocess.run([...], shell=False)` with explicit argument lists.
3. Never hardcode API tokens, cookies, or personal local paths; read credentials from environment variables and mask them in logs.
4. Keep every automated delivery in `HOLD` until a human reviews and approves publishing.

### Test your plugin

`tests/test_plugins.py` installs tiny packages with all five groups and shows the smallest class that works for each.

## 繁體中文

插件是裝在 FrameCraft 旁邊的 Python 套件，用 entry points 登記類別，FrameCraft 會自己找到。

**插件是任意程式碼。** 它擁有你的全部權限：能讀你的檔案與環境變數，也能連網。FrameCraft 不做隔離，以下規則只約束願意遵守的作者。只安裝你信任的套件，安裝前先看過內容。

### 五個群組

| Entry point 群組 | 物件 | 用在哪裡 |
|---|---|---|
| `framecraft.backends` | `framecraft.backends.registry` 的 `Backend(...)`，其 `cls` 為 `RenderBackend` | 鏡頭的 `engine` |
| `framecraft.tts` | `TTSProvider` 類別 | 旁白段落的 `provider` |
| `framecraft.publishers` | `SocialPublisher` 類別 | `--platforms` |
| `framecraft.sources` | `framecraft.sources.base` 的 `MediaSource` 類別 | 鏡頭的 `fetch` |
| `framecraft.exporters` | `framecraft.export.base` 的 `Exporter` 類別 | `framecraft export --to` |

- entry point 的名稱必須等於類別的 `name` 屬性，只能用英數字、`-`、`_`。
- 名稱已被占用，或有兩個套件搶同名，都不採用。插件不會取代既有項目。
- 類別以無參數方式建立；後端與發布平台依各自的基底類別。
- `framecraft doctor` 列出每個插件的群組、套件，以及未採用的原因。
- MCP 伺服器不會執行來源插件、匯出插件或插件的發布平台。

### 素材來源

範例程式見上方英文段落。`fetch(ref, folder)` 把一個影片檔放進 `folder`，回傳 `Download`。FrameCraft 會解碼檢查一次，保存在狀態資料夾的 `sources`，再與其他片段走同一套轉檔。要讓使用者看到原因，請丟出 `BackendError`；其他例外只顯示類型。`ref` 不會以 `-` 開頭，也沒有換行，但它來自企劃，而企劃可能是別人寫的，仍要自己檢查。

### 權利：來源插件能做與不能做的

| 插件說 | `provenance.json` 記錄 | 你在 `assets` 寫 `allowed` |
|---|---|---|
| `allowed` | `unknown`：商用影片以 `RIGHTS_BLOCKED` 停下 | 放行 |
| `unknown` 或沒說 | `unknown`：同上 | 放行 |
| `forbidden` | `forbidden` | **仍為 `forbidden`** |

程式不可能知道你能不能用某段素材，所以它的 `allowed` 只在 `caveat` 留下註記。只寫授權名稱、沒寫 `"commercial_use": "allowed"` 的項目不會放行。你的申報只被記錄，不被查證：**那是你的聲明，不是授權證明。** 這條界線只管來源插件，引擎與人聲插件的說法照原樣記錄。

### yt-dlp 插件的規則

FrameCraft 不含下載器，也不推薦任何一個。要寫這種插件，請遵守：

1. 以參數清單啟動程式，絕不經過 shell。網址前面加 `--`，讓它不可能變成選項。
2. 一定要加 `--ignore-config`。設定檔裡可能藏有 `--exec`、cookie 或代理，從企劃完全看不出來。
3. 禁用 `--exec` 與任何會啟動其他程式的選項，也不從企劃接收選項。
4. 禁用 `--cookies-from-browser` 與 `--cookies`：那等於交出你的登入身分。需要登入的內容就不抓，也不繞過 CAPTCHA、付費或防拷。
5. 只收 `https` 網址，一次一支（`--no-playlist`），限制大小與時間，只寫進指定的資料夾。
6. `commercial_use` 保持 `unknown`。網站上的授權欄位只是上傳者自己填的，可放進 `license_id`，但那是聲稱，不是許可。頁面寫明禁止時請回報 `forbidden`。
7. 網站條款與當地法律仍然適用。只抓自己的影片，或已取得許可的影片。

上方英文段落有一份草稿，本專案沒有拿它連過任何網站。

### 匯出格式，以及 CapCut／剪映

`write(edit, folder)` 寫出檔案並回傳名稱，`lost(edit)` 列出該格式裝不下的東西。`edit` 一律以整數幀計。`media.url` 相對於 `folder` 且經百分號編碼；請勿自行改成絕對路徑，那會把使用者名稱寫進檔案。`Edit` 沒有的內容，報告的 `lost` 已經列出，請只補充你的格式額外遺失的部分，不要多作宣稱。

CapCut 與剪映沒有公開的專案格式，所以 FrameCraft 不內建。沒有插件時，手動匯入 `media` 的片段、`audio` 的分軌與 `.srt` 即可。插件可以依 `edit` 寫出一個草稿資料夾並回傳其名稱。這類草稿依據的是他人整理出來的格式，任何更新都可能失效，新版剪映還會加密草稿。請在插件註明試過的版本，一律寫新草稿、不改既有草稿，也不要破解加密。

### 安全外部工具橋接範本（Flow／Colab／Blender／ComfyUI／SwarmUI）

v2.2.0 在 `examples/plugins/` 提供四份零密鑰、零本機個人路徑的社群橋接範本：

| 工具 | 範本檔案 | 安全與交付契約 |
|---|---|---|
| Google Flow／外部傳輸 | [flow_bridge_template.py](../examples/plugins/flow_bridge_template.py) | 接收 `-- job.json`、白名單欄位驗證、關鍵幀 SHA-256 校驗，交付強制維持 `HOLD` |
| 遠端 Colab GPU | [colab_notebook_bridge_template.py](../examples/plugins/colab_notebook_bridge_template.py) | 強制 `FRAMECRAFT_DISABLE_LOCAL_GPU=1`（零本機 GPU）、暫存 session 自動清理、回傳成片經 `is_media()` 與 SHA-256 驗證 |
| Blender CLI 無介面算圖 | [blender_cli_bridge_template.py](../examples/plugins/blender_cli_bridge_template.py) | 強制 `subprocess.run([...], shell=False)` 搭配 `--`、副檔名白名單（`.json`、`.py`、`.blend`、`.glb`、`.gltf`）與工作區沙盒驗證 |
| ComfyUI API 工作流 | [comfyui_workflow_template.json](../examples/plugins/comfyui_workflow_template.json) | 標準化參數注入（`prompt`、`negative_prompt`、`seed`、`width`、`height`、`steps`、`cfg`），授權預設 `unknown` 待人工申報 |

若需對接 **SwarmUI** 或通用雲端非同步端點（**Modal／Replicate／fal／RunPod**），FrameCraft 亦內建 `swarmui`（`FRAMECRAFT_SWARMUI_URL`）與 `http_job`（`FRAMECRAFT_HTTP_JOB_SUBMIT_URL`＋強制 `--max-usd` 預算鎖，預設 `0.0`），所有網路請求皆強制經由 `framecraft/net_guard.py`。

橋接插件安全紅線：
1. 外部參數一律以 `-- job.json` 傳入，絕不把企劃文字送進 shell。
2. 一律使用 `subprocess.run([...], shell=False)` 參數清單。
3. 絕不硬編密鑰、cookie 或個人本機路徑；憑證只從環境變數讀取，記錄與錯誤訊息一律遮罩。
4. 所有自動化交付維持 `HOLD`，由人工審片後自行決定是否發佈。

### 測試你的插件

`tests/test_plugins.py` 會安裝含五個群組的小型套件，並示範每一組最小可用的類別。
