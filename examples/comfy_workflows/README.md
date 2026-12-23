# ComfyUI workflows for the engine `custom` / 引擎 `custom` 的 ComfyUI 工作流

## English

Two plain workflows in API format, made of nodes that come with ComfyUI. Replace the `YOUR_...` file names with models you have. They were checked against fake servers, not on a real one.

| File | Does | `bind` |
|---|---|---|
| `text_to_image_api.json` | One still from a prompt | `prompt` 6.inputs.text, `negative_prompt` 7.inputs.text, `seed` 3.inputs.seed, `width` 5.inputs.width, `height` 5.inputs.height |
| `image_to_video_api.json` | A clip from a start frame, laid out for Wan 2.2 5B; size a multiple of 32, `frame_step` 4 | the same for 6, 7 and 3; `width`, `height`, `frames` in 55.inputs.width, .height, .length; `image` 52.inputs.image |

Your own workflow: open it in ComfyUI, choose "Export (API)", and look up the node ids in the file. A shot in a brief:

```json
{"picture": "Grass on a hill", "cause": "Wind bends it", "seconds": 2, "kind": "video", "engine": "custom", "start": "hill.png",
 "job": {"width": 704, "height": 1280},
 "params": {"workflow": "examples/comfy_workflows/image_to_video_api.json", "frame_step": 4,
            "bind": {"prompt": "6.inputs.text", "seed": "3.inputs.seed", "width": "55.inputs.width", "height": "55.inputs.height",
                     "frames": "55.inputs.length", "image": "52.inputs.image"},
            "rights": {"model": "your model", "license_id": "its licence", "nc_restricted": null}}}
```

| Field of `params` | Meaning |
|---|---|
| `workflow` | Path of the API export |
| `bind` | Value to `"<node id>.inputs.<field>"`, or to a list of them. Values: `prompt`, `negative_prompt`, `seed`, `width`, `height`, `frames`, `fps`, `image`, `end_image`. The input has to exist, hold the same type and not be connected to another node. An empty `negative_prompt` keeps the one in the file |
| `output` | Node id of the result, needed when several nodes save something, or when ComfyUI refused, or may have refused, a part of the workflow |
| `frame_step` | The model renders `frame_step * n + 1` frames: 4 for Wan and HunyuanVideo, 8 for LTX-Video |
| `rights` | `nc_restricted: true` blocks a commercial film, `false` says that commercial use is allowed, `null` is unknown and blocks it too |

The workflow may save pictures or a video file. Pictures are played at the frame rate of the job; set `"job": {"fps": 16}` for a model made for 16 fps.

## 繁體中文

兩份 API 格式的簡單工作流，只用 ComfyUI 內建節點。請把 `YOUR_...` 換成你有的模型檔名。只以假伺服器驗證過，沒有在真實伺服器跑過。

| 檔案 | 作用 | `bind` |
|---|---|---|
| `text_to_image_api.json` | 由提示詞產生一張圖 | `prompt` 6.inputs.text、`negative_prompt` 7.inputs.text、`seed` 3.inputs.seed、`width` 5.inputs.width、`height` 5.inputs.height |
| `image_to_video_api.json` | 由首幀產生片段，依 Wan 2.2 5B 配置；尺寸為 32 的倍數，`frame_step` 為 4 | 6、7、3 同上；`width`、`height`、`frames` 對應 55.inputs.width、.height、.length；`image` 對應 52.inputs.image |

用自己的工作流：在 ComfyUI 開啟後選「Export (API)」，再從檔案查節點編號。企劃寫法見上方英文段的 JSON。

| `params` 欄位 | 說明 |
|---|---|
| `workflow` | API 匯出檔的路徑 |
| `bind` | 值對應到 `"<節點編號>.inputs.<欄位>"`，或一組清單。可用的值：`prompt`、`negative_prompt`、`seed`、`width`、`height`、`frames`、`fps`、`image`、`end_image`。該欄位必須存在、型別相同，且沒有接到其他節點。`negative_prompt` 為空時保留檔案原本的內容 |
| `output` | 成品的節點編號，多個節點都存檔，或 ComfyUI 拒絕（或可能拒絕）了部分工作流時才需要 |
| `frame_step` | 模型輸出 `frame_step * n + 1` 幀：Wan 與 HunyuanVideo 為 4，LTX-Video 為 8 |
| `rights` | `nc_restricted: true` 會擋下商用影片，`false` 表示允許商用，`null` 為未知，同樣擋下 |

工作流可以存圖片或影片檔。圖片依工作的幀率播放；模型以 16 fps 訓練時請設 `"job": {"fps": 16}`。
