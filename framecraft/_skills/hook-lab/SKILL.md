---
name: hook-lab
description: Design the opening of a short video before anything is rendered - choose one idea, write one-change A/B variants as briefs with framecraft hooks, and check the finished opening with framecraft hook-gate. Use when somebody needs a hook, hook variants or a plan for a hook test. To measure pacing and rhythm of a finished film use viral-retention-eval instead.
---

# Hook lab

Work here ends where the picture starts to be judged. `viral-retention-eval` measures a finished film; this manual decides what to make.
No rule below predicts views. Every limit is an editorial starting point and `UNVERIFIED`.

## 1. One idea

Write one sentence: what does the viewer see in the first picture, and which question does it open? If it needs a second sentence, choose again.

| Rule | Checked by |
|---|---|
| The film starts with a picture, not with black | `HOOK_BLACK`, fails the film |
| Something moves within 0.25 s, and most of the first 2 s | hook lines of `framecraft structure`, fails the film |
| The first text stands within 0.5 s | `HOOK_TEXT_LATE`, warning |
| The first word is spoken within 0.5 s | `HOOK_VOICE_LATE`, warning; not measured with estimated word times |
| Text can be read while it is there: 9 Chinese characters or 4 Latin words per second | `HOOK_TEXT_DENSE`, warning |
| Something is heard in the first second | `HOOK_SILENT`, warning |
| No strobe | `FLASH_LIMIT`, fails the film |
| The first picture holds the subject, not a logo | editorial judgement, not measurable |
| The hook promises only what the film shows | editorial judgement, not measurable |
| The text adds to the picture instead of naming it | editorial judgement, not measurable |

## 2. Variants with one change

Put the control first on every axis. Change what the viewer notices: words, picture effect, place of the text. Leave the rest alone.

```json
{"card": ["Look at the light", "Why does it bend?"], "params.effect": ["caustics", "nebula"]}
```

```bash
framecraft hooks examples/brief.json --axes axes.json --out variants
framecraft autopilot variants/H01.brief.json --ab --out out/H01
```

Every brief holds the control as hook A and one change as hook B. Axes: `card`, `card_position`, `card_style`, `card_motion`, `enter`, `camera`, `params.NAME`, and `picture` or `cause` for shots that an AI engine makes. An axis that would leave the picture as it is, is refused. Read `copy_errors` in `matrix.json`: such a text breaks a rule of the suite.

## 3. Check the opening

```bash
framecraft hook-gate out/H01/film_B.mp4 --timeline out/H01/film_B.timeline.json
```

A warning is a question, not an order. Keep a slow opening when the slowness is the idea, and say so. `unmeasured` is not a pass: name it in your answer.

## 4. Test with people

1. Before publishing write down the metric, the sample size and the end date.
2. Same audience, hour and caption. One variant against the control at a time.
3. Compare the exports. `INSUFFICIENT_SAMPLE` and `NO_DIFFERENCE_FOUND` are results: report them as they stand.

```bash
framecraft analytics studio.csv --variant A=VIDEO_ID --variant B=VIDEO_ID --out numbers
```

Never call a variant the winner because it looks better, because a gate liked it, or because its number is higher in a sample that is too small.
