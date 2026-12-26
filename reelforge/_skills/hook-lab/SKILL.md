---
name: hook-lab
description: Editorial hook design, single-variable A/B testing discipline, and honest live-test analysis in ReelForge.
---

# Hook lab (irreducible judgment rules)

Every forecast is `UNVERIFIED`. Never predict views or watch time from gate scores or treat editorial defaults as platform data.

```bash
reelforge hooks examples/brief.json --axes axes.json --out variants
reelforge hook-gate out/film_B.mp4 --timeline out/film_B.timeline.json
```

## Opening judgment

1. State in one sentence what frame 0 shows and what open question earns attention; open on the subject, never a logo.
2. Text adds context instead of repeating what is already obvious on screen.
3. Keep a slow opening only when slowness is the intentional concept, and document why; never ignore `unmeasured` fields.
4. Vary shot subjects and lengths by beat; run `reelforge rhythm` and `reelforge hook-gate` instead of guessing thresholds.

## A/B testing discipline

- Put the control first on every axis and change exactly ONE variable per test.
- Pre-register metric, sample size, and end date before publishing; hold audience, posting hour, and caption constant.
- Report `INSUFFICIENT_SAMPLE` and `NO_DIFFERENCE_FOUND` honestly; never declare a winner from aesthetics or underpowered runs.
