# Prose Audit, Blinded Ablation, Formal Invariants & v2.0.0 Benchmarks / 文件盤點、盲測消融、不變量證明與效能實測

## English

### 1. Baseline Prose & Skill Inventory (on `8f5e593`, v1.6.0)

Before v2.0.0, FrameCraft shipped **24 prose/doc/skill files (261,414 bytes, 3,207 lines)**, including **7 agent `SKILL.md` files (21,506 bytes, 378 lines)**. Every claim across the 7 skill files was classified into three buckets:

| File (v1.6.0) | Bytes | (a) Restates code/types (Delete) | (b) Mechanically enforceable (Convert to lint/test/CLI) | (c) Irreducible judgment (Keep concisely) | v2.0.0 Action |
|---|---:|---|---|---|---|
| `cloud-video-production/SKILL.md` | 6,000 | CLI flag tables, backend table duplicating `framecraft backends`, `Brief` JSON prose | `framecraft schema brief/timeline/job/words`, `lint-rules`, `audio-realism` | Approval/rights/spending boundaries, honest licences, stop-on-CAPTCHA/halt | **Kept & tightened** (2,649 B) |
| `hook-lab/SKILL.md` | 3,296 | Threshold table duplicating `hook_gate.py` | `framecraft rhythm`, `hook-gate`, `structure` | One-idea framing, text adds to picture, A/B discipline, `UNVERIFIED` forecasts | **Kept & tightened** (1,825 B) |
| `creator-visual-grammar/SKILL.md` | 3,248 | Render pipeline order, preset defaults duplicating `master_assembler.py` | `FLASH_LIMIT`, `lint-rules` web_renderer determinism | Narrative justification for effects, synthetic motion honesty | **Kept & tightened** (1,612 B) |
| `audio-mastering-vqa/SKILL.md` | 2,857 | Loudness thresholds duplicating `vqa_gate.py`, FFmpeg boilerplate | `vqa_gate.py`, `audio_realism_gate.py` (80 Hz HPF, Foley ceilings, wrong proxies) | 1-line summary folded into `cloud-video-production` | **Pruned by ablation** |
| `viral-retention-eval/SKILL.md` | 2,285 | Structure gate thresholds duplicating `structure_gate.py` | `structure_gate.py`, `visual_rhythm_gate.py` | Merged into `hook-lab` | **Pruned by ablation** |
| `image-keyframe-craft/SKILL.md` | 2,019 | `JobSpec` still JSON duplicating schema | `lint-rules --prompt` (bans `8K`, `masterpiece`, checks `cause`) | `edit_from` rule folded into `cloud-video-production` | **Pruned by ablation** |
| `threejs-shader-motion/SKILL.md` | 1,801 | CLI flags duplicating `--help` | `lint-rules --all` (bans `Date`, `Math.random`, `rAF`, `useFrame` in `web_renderer/`) | Shader rule folded into `creator-visual-grammar` | **Pruned by ablation** |

Total agent-facing skill footprint shrank from **21,506 bytes (7 files) to 6,086 bytes (3 files) — a 71.7% reduction**.

### 2. Pre-Registered Blinded 3x3 Ablation Study

Executed with `framecraft.qa.ablation_harness` across 9 fresh isolated worker sessions (`gemini-4-neon-high`, 3 replicates per condition, locked `prereg.json`, `margin = 2.0` pts on a 30-pt rubric). Dogfooding the harness on real transcripts also uncovered and fixed two real false-positive bugs in `ablation_harness.py` (substring `CROSS_LEAK` and string-concatenation `OUTSIDE_ACCESS`). All 9/9 runs audited `valid=True`, 0 leaks, 0 tampering.

Graded blindly on anonymized `PACKET.md` by two independent judges: (1) a separate model family (`Gemini Carbon (High)`), and (2) an automated Pydantic + math probe scorer.

| Condition | Skill Files | Bytes | Combined Median (30 pt) | Blind Carbon Median | Automated Probe Median | `Brief.model_validate` Pass |
|---|---:|---:|---:|---:|---:|---:|
| `A_full` | 7 | 21,506 | 28.20 | 29.90 | 26.50 | 0 / 3 (10–11 errs) |
| `B_domain` | 3 | 12,544 | **27.15** | **28.80** | **25.50** | 0 / 3 (9–21 errs) |
| `C_minimal` | 0 (`INSTRUCTIONS.md`) | 804 | 23.25 | 24.50 | 22.00 | 0 / 3 (27–30 errs) |

- **Step 1 (`A_full` vs `B_domain`)**: Lead = **+1.05 pts** (Carbon: +1.10, Probe: +1.00) < pre-registered `margin = 2.0` -> **PRUNE the 4 redundant skills (`keep = B_domain`)**.
- **Step 2 (`B_domain` vs `C_minimal`)**: Lead = **+3.90 pts** (Carbon: +4.30, Probe: +3.50) >= `margin = 2.0` -> **KEEP `B_domain`**.
- **Recurring failure mode converted to code**: 0/9 trials passed `Brief.model_validate` because agents had to guess field names (`width`/`height` vs `size`, `hooks` dict vs list) from prose. Added `framecraft schema brief|timeline|job|words` to eliminate schema guessing mechanically.

### 3. Fifteen Implicit-Invariant Counterexamples Fixed & Verified

All 15 real counterexamples discovered in v1.6.0 are now fixed and locked behind regression tests (`tests/test_invariants_formal.py`) and 14 shrinking property-based test families (`tests/test_bug_properties.py`, zero external dependencies):

1. `clip/silence.py`: zero-width word slice `StopIteration`, end-tolerance clamping, trailing partial window RMS dilution.
2. `clip/beatsync.py`: `snap_brief()` violating `transition.frames` minimum or 60 s shot maximum.
3. `post/master_assembler.py`: IEEE-754 `step = -1` negative `POP` index in `mask_at()`.
4. `post/master_assembler.py`: small-`size` `rim > pad // 2` backing overestimate and empty `worst()` returning `inf`.
5. `qa/flash_gate.py`: hardcoded 6-frame lookback missing 60 fps WCAG 2.3.1 saturated-red flashes.
6. `backends/fal_video.py`: case-sensitive `https:` / `data:` URL regex bypass.
7. `backends/flow.py`: missing `gt=0` on gap/cooldown and non-deterministic set iteration in `reconcile()`.
8. `mcp_server.py`: Windows drive-relative (`C:secret.yaml`), root-relative (`\outside`), and NUL-byte `_inside()` bypass.
9. `pipeline/autopilot.py`: provenance `add()` failing to downgrade `allowed` -> `unknown` on reused `asset_id`.
10. `audio/voiceover.py`: `track()` negative slice crash when `at >= len(mix)` or wraparound when `start < 0`.
11. `audio/words.py`: `_place()` rounding collision collapsing `start_s == end_s`.
12. `qa/vqa_gate.py`: anti-phase `-inf` mono LUFS emitting non-JSON `Infinity` and 0-sample `sound_delay()` crash.
13. `orchestration/cpm_dag.py`: non-finite `inf`/`NaN` task durations, tiny-duration (`< 1e-6`) capacity skip, and Flow starvation of unrelated free projects.
14–15. `qa/ablation_harness.py`: substring `CROSS_LEAK` false positive and string-concatenation `OUTSIDE_ACCESS` false positive.

### 4. Head-to-Head Benchmarks (`8f5e593` v1.6.0 vs v2.0.0)

Measured on Windows 11 (Python 3.13, NumPy 2.5, FFmpeg) in identical synthetic workloads with 100% output parity verified:

| Workload | v1.6.0 (`8f5e593`) | v2.0.0 | Speedup |
|---|---:|---:|---:|
| `media.audio_seconds` (10x 60s WAV) | 408.61 ms | 0.47 ms | **862.0x** |
| `structure_gate.onsets` (60s WAV) | 496.44 ms | 104.45 ms | **4.75x** |
| `clipper.edges` + `candidates` (1h, 6000 words) | 112.30 ms | 25.29 ms | **4.44x** |
| `media.probe` (5x same MP4) | 195.74 ms | 46.85 ms | **4.18x** |
| `silence.retime` (6000 words, 400 runs) | 132.23 ms | 33.01 ms | **4.01x** |
| `structure_gate.detect_cuts` (300 frames) | 93.47 ms | 32.98 ms | **2.83x** |
| `vqa_gate.black_frames` (300 low-key frames) | 89.93 ms | 36.20 ms | **2.48x** |
| `procedural.ribbons` (30f @ 720x1280) | 1111.95 ms | 692.14 ms | **1.61x** |
| `procedural.caustics` (30f @ 720x1280) | 703.22 ms | 500.98 ms | **1.40x** |
| `words.align_script_to_asr_words` (600 words) | 169.61 ms | 123.04 ms | **1.38x** |

---

## 繁體中文

### 1. 文件與手冊盤點（基準 `8f5e593`，v1.6.0）

v2.0.0 改版前共計 24 份文件與手冊（261,414 bytes，3,207 行），其中 7 份代理手冊 `SKILL.md` 共 21,506 bytes。逐條分類為「複述程式（刪）」「可機械化檢查（轉為 lint／閘門／CLI 後刪）」「不可約減的人類判斷（精簡保留）」後，代理手冊由 **7 份（21,506 bytes）縮減為 3 份（6,086 bytes），減少 71.7%**。

### 2. 預註冊 3x3 盲測消融計分卡

以 `framecraft.qa.ablation_harness` 執行 9 次隔離執行（3 組 x 3 次，預註冊 `margin = 2.0` 分，滿分 30 分），全部 9/9 通過稽核（0 洩漏、0 篡改），並由獨立盲審模型（`Gemini Carbon (High)`）與自動化探針雙軌評分：

- `A_full`（7 份手冊，21,506 B）：綜合中位數 **28.20**（盲審 29.90／探針 26.50）
- `B_domain`（3 份核心手冊，12,544 B）：綜合中位數 **27.15**（盲審 28.80／探針 25.50）
- `C_minimal`（0 份手冊，804 B）：綜合中位數 **23.25**（盲審 24.50／探針 22.00）
- **判定**：`A_full` 僅領先 `B_domain` **+1.05 分**（低於門檻 2.0 分），依預註冊規則**裁除 4 份冗餘手冊**（`audio-mastering-vqa`、`image-keyframe-craft`、`threejs-shader-motion`、`viral-retention-eval`）；`B_domain` 領先 `C_minimal` **+3.90 分**，保留並進一步精簡。
- **反覆失敗模式機械化**：9/9 次皆未通過 `Brief.model_validate`（因需從文字猜欄位名），已新增 `framecraft schema brief|timeline|job|words` 直接輸出權威 JSON Schema。

### 3. 15 項實測反例缺陷修復與屬性測試

15 項 v1.6.0 真實反例缺陷（詳見英文節列表）全數修復並鎖定於 `tests/test_invariants_formal.py`，且 14 個歷史缺陷家族全數轉為零外部依賴、可自動縮減反例的屬性測試（`tests/test_bug_properties.py`）。

### 4. 真實效能基準（`8f5e593` v1.6.0 對比 v2.0.0）

完整對比見上方英文表：`audio_seconds`（WAV）加速 **862.0x**，`structure_gate.onsets` 加速 **4.75x**，`clipper` 加速 **4.44x**，`probe` 快取加速 **4.18x**，`silence.retime` 加速 **4.01x**，`detect_cuts` 加速 **2.83x**，`black_frames` 加速 **2.48x**，且輸出 100% 一致。
