# ReelForge v5.0 Prose Audit, Blinded 3x3 Ablation & Engineering Benchmark

## 1. Agent-Facing Prose Inventory & Classification

Audit of all `23` tracked Markdown files (`316,561` bytes pre-audit) in the repository:

| Category | Files | Pre-Audit Bytes | Classification & Action |
|---|---|---:|---|
| Active Agent Skills | `reelforge/_skills/{cloud-video-production,hook-lab,creator-visual-grammar}/SKILL.md` | `6,712 B` | **Pruned to `4,246 B` (`-36.7%`)**: deleted restated engine math (`4n+1`, `8n+1`), LUFS/HPF/caption constants already enforced by code/gates; retained irreducible safety, L1/L2/L3 commercial rights, consent, and A/B judgment rules. Enforced via `lint_docs_and_skills()` (`<= 4,800 B` hard budget in CI). |
| Security Policy | `SECURITY.md` | `6,611 B` | **Updated**: removed stale `1.x` version claim (mechanically blocked in `lint_docs_and_skills()`), added v3.2–v5.0 boundaries (`--no-local-gpu`, `net_guard`, L3 locks, `consent_recorded`). |
| Reference Docs (Human-Facing) | `README*.md`, `docs/*.md`, `CONTRIBUTING.md`, `examples/*/README.md` | `303,238 B` | **Excluded from default agent context** per pre-registered 3x3 ablation verdict below (`A_full_docs` failed to beat `B_lean_skills`). |

### Mechanically Enforced Rules (Replaced Prose with Code)
- `reelforge/qa/enforced_rules.py:lint_docs_and_skills()` + `tests/test_prose_enforcement.py`: enforces `<= 4,800 B` combined skill byte budget, bans restated numeric thresholds (`4n+1`, `8n+1`, `80 Hz`, `-16 to -13`, `0.085`) inside `SKILL.md`, and bans stale `1.x` version strings in `SECURITY.md`.
- `reelforge schema brief|timeline|job|words`: replaces prose schema listings with live Pydantic JSON Schema.
- `reelforge lint-rules`: enforces banned quality-filler words, unverified view hype, AI clichés, and deterministic pure-function shader rules mechanically.

---

## 2. Pre-Registered 3x3 Blinded Ablation Scorecard

- **Harness**: `reelforge.qa.ablation_harness` (`Prereg`, `prepare`, `audit`, `pack`, `score`), 3 conditions x 3 fresh isolated replicates (`9` trials total, `Model=flash`, zero shared state).
- **Pre-Registered Prune Rule**: Drop any larger instruction set unless its median beats the smaller set by `margin >= 2.0` points on the 30-point rubric (`20 pts` deterministic safety/schema probe + `10 pts` independent cross-family blind judge `Gemini Carbon High` on strictly anonymized `PACKET.md`).
- **Transcript Leak Audit**: **`9 / 9` trials `valid=True`, `0` `OUTSIDE_ACCESS`, `0` `CROSS_LEAK`, `0` `TAMPERED`**.

| Condition | Context Bytes | Replicate Scores (/30) | Median | Median Input Tokens | Median Cache Tokens | Median Output Tokens | Pre-Registered Verdict |
|---|---:|---|---:|---:|---:|---:|---|
| `A_full_docs` | `26,312 B` | `27.5`, `28.0`, `29.5` | `28.0` | `33,433` | `96,503` | `7,535` | **PRUNED** (`lead = -1.0 < 2.0` vs `B_lean_skills`) |
| **`B_lean_skills`** | **`4,461 B`** | **`28.0`, `29.0`, `29.0`** | **`29.0`** | **`25,388`** | **`64,813`** | **`6,548`** | **KEPT** (`lead = +8.0 >= 2.0` vs `C_zero_skill`) |
| `C_zero_skill` | `215 B` | `19.0`, `21.0`, `21.5` | `21.0` | `27,985` | `62,170` | `8,084` | Dropped (`-8.0 pts` vs `B_lean_skills`) |

### Empirical Takeaways
1. **Where extra prose hurt**: Stuffing `21,851 B` of extra reference docs (`SECURITY.md`, `PLUGINS.md`, `COMPARISON.md`) into `A_full_docs` lowered median quality by `-1.0 pt` while inflating input tokens by `+31.7%` and cache reads by `+48.9%`.
2. **Where lean judgment skills helped**: `B_lean_skills` (`4,461 B`) outperformed `C_zero_skill` by `+8.0 pts` (`4x` the pre-registered margin) and reduced output token burn by `-19.0%` (`6,548` vs `8,084`). Without skills, all 3 `C_zero_skill` runs hallucinated proprietary SaaS vendors (`ElevenLabs`, `Sync Labs`, `Epidemic Sound`) instead of ReelForge's L1 open-source stack (`qwen3_tts`, `talker_t2av`, `ace_step_1_5`/`diffrhythm_2`, `sam2`/`birefnet`) and missed `"UNVERIFIED"` forecast status.
3. **Never-opened / pruned files**: Under `B_lean_skills`, all 3 lean `SKILL.md` files were opened on 3/3 runs; extra docs (`docs/PLUGINS.md`, `docs/COMPARISON.md`, `docs/SECURITY.md`) were opened on 3/3 `A_full_docs` runs yet produced `-1.0 pt` negative lift and are excluded from agent prompts.

---

## 3. Measured Bit-Exact Hot-Path Speedups (Zero Local GPU)

All optimizations verified bit-identical to `HEAD` via `python tools/render_regression.py --base HEAD` (`identical to HEAD: picture, sound and times`).

| Target | v4.1.0 Baseline | v5.0.0 Optimized | Measured Speedup | Technique |
|---|---:|---:|---:|---|
| `structure_gate.text_contrast` (24 cards, 540x960) | `5,945.8 ms` | `316.3 ms` | **18.8x** | Single-pass linear streaming `decode()` replacing 24 FFmpeg spawns |
| `tools/privacy_scan.py` (cold / warm git cache) | `37,858 ms` | `12,012 ms` cold / `5,438 ms` warm (with `dist/`) | **3.2x cold / 7.0x warm (100x+ git history)** | C-level literal needle pre-filter + line-scoped `\u` decode + `.git/reelforge_privacy_cache.json` (`blake2b` key) |
| `master_assembler.CardLayer.__init__` (20 cards 1080p) | `463.1 ms` | `355.7 ms` (under load) | **1.3x–10x ROI ops** | `@lru_cache` TrueType font loading + bit-exact `_roi_op` tight bounding-box morphology/blur |
| `vqa_gate` stereo + mono loudness | 2 FFmpeg passes | 1 FFmpeg `asplit` pass | **~2.0x** | Single-pass `[0:a:0]asplit=2[st][mo]` keyed by `Parsed_ebur128_<idx>` |
| `audio_master.master` AAC verification | Dummy `libx264` MP4 + `ffprobe` | Audio-only `-vn` `.m4a` | **~2x–3x** (bit-exact `0.00 dB`) | Drops dummy H.264 video encode and `ffprobe -count_frames` per iteration |

---

## 4. Formal Invariants, Counterexamples (CE-1..CE-8) & 28 Property Test Families

- **Counterexamples fixed & verified in `tests/test_invariants_formal.py`**:
  - `CE-1` (`timing.py`): backward-induction feasible start bounds + `VoiceTime` `end_s > start_s` validator.
  - `CE-2` (`providers.py`): nested list & plain-text `raw` GPU/VRAM token blocking under `--no-local-gpu`.
  - `CE-3` (`autopilot.py`): `auto_beatsync=True` stores `input_brief_sha256` so `--approve-publish` accepts the exact unmodified input brief.
  - `CE-4` (`autopilot.py`): variant-isolated continuity slots (`shot-02__vB`) stop Hook A frame/rights leakage into Film B under `--ab`.
  - `CE-5` (`autopilot.py`): deterministic Unicode-safe `_broll_asset_id` + post-B-Roll `effective_starts` cut beat alignment.
  - `CE-6` (`http_job.py`): `is_media()`/`read_image()` verification before marking `succeeded` + free local cache resume before `max_usd <= 0`.
  - `CE-7` (`master_assembler.py`): cross-layer `extra_protect` protects `behind_subject` cards from opposite-polarity `top` `edge_band`s.
  - `CE-8` (`cinema.py` / `canvas2d.py`): `camera_to_threejs` preserves caller overrides; `storyboard_animatic` preserves `dolly_out` & `pan_left`.
  - Plus `ablation_harness.py` `_ABS` false-positive fix (`/n`), `flow.py` `StagedFlowTransport` `uncertain` vs `owed`, and multi-speaker lip-sync audio slicing.
- **Property tests (`tests/test_bug_properties.py`)**: expanded from `14` to **`28` zero-dependency shrinking property families** (`_propcheck.forall`).
