# Skills showcase / Skill 效果展示

Every picture is rendered by `python tools/make_demos.py` on the CPU. The numbers on them are read from the gate results of films made in the same run.

所有圖片都由 `python tools/make_demos.py` 以 CPU 算出，圖上的數字讀自同一次執行的閘門結果。

## English

### 1. Zero to publish

![Eight stages](demos/demo_pipeline_architecture.png)

Manual: [framecraft/_skills/cloud-video-production](../framecraft/_skills/cloud-video-production/SKILL.md)

```bash
framecraft autopilot --demo --out out/demo
```

Eight stages, one film, one package. `--ab` makes a second film with the other hook. A stage that does not pass stops the run.

### 2. Shader and light effects

![Shader effects](demos/demo_skill_glsl_shader.gif)

Manual: [framecraft/_skills/creator-visual-grammar](../framecraft/_skills/creator-visual-grammar/SKILL.md)

```bash
framecraft fx examples/fx_scene.json --out fx.mp4
```

| Engine | Effects | Use it for |
|---|---|---|
| `threejs` | GLSL caustics, light shaft, particles, a lit shape or your GLB | A real 3D subject |
| `procedural` | `nebula`, `caustics`, `ribbons`, `network`, each with `dark`, `mid`, `light` and `speed` | Fast backgrounds, no browser |

The same seed gives the same frames. Try a `procedural` shot by editing `params` in [examples/brief.json](../examples/brief.json).

### 3. Kinetic text and clean backings

![Kinetic text](demos/demo_skill_kinetic_typography.gif)

A card in a timeline:

```json
{"text": "Follow the glow", "first": 3, "last": 60, "position": "bottom", "backing": "edge_band", "motion": "rise", "motion_frames": 12}
```

| `backing` | Looks like | Good for |
|---|---|---|
| `edge_band` | A film gradient from the frame edge | Top and bottom text |
| `clean_shadow` | A soft glow along the letters | Center text on a busy picture |
| `box` | A soft plate behind each line | Longer text |

The strength is solved per card on the real frames, then contrast is measured again on the encoded H.264 film. A color that cannot reach the target raises an error.

### 4. Quality gates

![Gate report](demos/demo_skill_vqa_frozen_bg.png)

Manual: [framecraft/_skills/cloud-video-production](../framecraft/_skills/cloud-video-production/SKILL.md)

```bash
framecraft vqa master.mp4 --size 720x1280
framecraft structure master.mp4 --timeline timeline.json
```

In this sample the ball moves, so an ordinary static check passes. The border of the picture does not move for 1.75 s, so the frozen background check fails the film.

How it works: the outer 11% of the picture is split into tiles, and flat tiles are left out. A run is frozen while at least 65% of the tiles match its first frame. A jump of up to 4 frames that returns to the same picture is an encoder pulse and does not break the run.

### 5. Six platforms

![Publish matrix](demos/demo_publish_matrix.png)

```bash
framecraft publish --video film.mp4 --platforms all --meta examples/publish_meta.json --out out/publish
```

`post.md` has the text to paste, `post.json` has the exact request, and `precheck.json` lists every check, including the rights of the assets. Nothing is sent without `--approve-publish`.

### More manuals

[hook-lab](../framecraft/_skills/hook-lab/SKILL.md), [creator-visual-grammar](../framecraft/_skills/creator-visual-grammar/SKILL.md) (4 redundant manuals were pruned by blinded ablation; see [PROSE_AUDIT_AND_ABLATION.md](PROSE_AUDIT_AND_ABLATION.md))

## 繁體中文

### 1. 從零到發布

圖見上方第 1 節。手冊：[framecraft/_skills/cloud-video-production](../framecraft/_skills/cloud-video-production/SKILL.md)

```bash
framecraft autopilot --demo --out out/demo
```

八個階段、一支影片、一份發布包；加 `--ab` 會多一支換鉤子的影片。任何階段沒過就停。

### 2. 著色器與光影

手冊：[framecraft/_skills/creator-visual-grammar](../framecraft/_skills/creator-visual-grammar/SKILL.md)

| 引擎 | 效果 | 適合 |
|---|---|---|
| `threejs` | GLSL 水光、光束、粒子、打光形體或你的 GLB | 真的 3D 主體 |
| `procedural` | `nebula`、`caustics`、`ribbons`、`network`，可調 `dark`、`mid`、`light`、`speed` | 快速背景，不需瀏覽器 |

相同 seed 產生相同畫面。改 [examples/brief.json](../examples/brief.json) 的 `params` 就能試。

### 3. 動態字卡與乾淨襯底

| `backing` | 外觀 | 適合 |
|---|---|---|
| `edge_band` | 從畫面邊緣淡入的電影漸層 | 上方與下方字卡 |
| `clean_shadow` | 沿字形的柔和光暈 | 複雜畫面中央的字 |
| `box` | 每行後方的柔邊底板 | 較長的文字 |

強度依實際畫面逐張求解，編碼成 H.264 後再量一次對比。達不到目標的文字顏色會直接報錯。

### 4. 品質閘門

手冊：[framecraft/_skills/cloud-video-production](../framecraft/_skills/cloud-video-production/SKILL.md)

範例中的球一直在動，所以一般靜止檢查會通過；但畫面外框有 1.75 秒沒動，凍結背景檢查因此判定失敗。

做法：把畫面外圍 11% 切成小格，排除沒有紋理的格子。至少 65% 的格子與該段第一幀相同，就算凍結。4 幀以內跳動後又回到同一畫面，屬於編碼脈衝，不會打斷判定。

### 5. 六個平台

`post.md` 是可直接貼上的文案，`post.json` 是實際請求內容，`precheck.json` 列出每項檢查，包括素材權利。沒有 `--approve-publish` 就不會送出。

### 其他手冊

[hook-lab](../framecraft/_skills/hook-lab/SKILL.md)、[creator-visual-grammar](../framecraft/_skills/creator-visual-grammar/SKILL.md)（其餘 4 份手冊依盲測消融規則裁除，見 [PROSE_AUDIT_AND_ABLATION.md](PROSE_AUDIT_AND_ABLATION.md)）
