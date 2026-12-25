---
name: hook-lab
description: Design short-video openings, build one-change A/B hook variants with framecraft hooks, check pacing/repetition with framecraft rhythm and hook-gate, and analyze live tests honestly.
---

# Hook lab & retention evaluation

Every forecast is `UNVERIFIED`. Never predict views or watch time from gate scores, and never present editorial starting points as platform data.

```bash
framecraft hooks examples/brief.json --axes axes.json --out variants
framecraft autopilot variants/H01.brief.json --ab --out out/H01
framecraft hook-gate out/H01/film_B.mp4 --timeline out/H01/film_B.timeline.json
framecraft structure out/H01/film_B.mp4 --timeline out/H01/film_B.timeline.json
framecraft rhythm --brief examples/brief.json --preset viral_short
framecraft analytics studio.csv --variant A=VIDEO_ID --variant B=VIDEO_ID --out numbers
```

## Editorial judgment rules (not mechanically decidable)

1. One idea: state in one sentence what the first frame shows and which question it opens.
2. First picture holds the subject, not a logo; promise only what the film actually delivers.
3. Text adds to the picture instead of merely repeating what is already obvious on screen.
4. Keep a slow opening only when slowness is the intentional creative concept, and state why; never ignore `unmeasured` fields.
5. Vary shot subjects and lengths by narrative beat (avoid >2 consecutive cuts of the same subject or >45% single-subject monotony unless intentionally single-subject; checked by `framecraft rhythm`).

## A/B testing discipline

- Put the control first on every axis and change exactly ONE variable per test (`card`, `card_position`, `card_style`, `card_motion`, `enter`, `camera`, `params.NAME`, `picture`, or `cause`).
- Pre-register metric, sample size, and end date before publishing; hold audience, posting hour, and caption constant.
- Report `INSUFFICIENT_SAMPLE` and `NO_DIFFERENCE_FOUND` honestly; never declare a winner from aesthetics, gate scores, or underpowered samples.
