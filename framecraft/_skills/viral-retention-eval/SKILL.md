---
name: viral-retention-eval
description: Measure the structure of a short video with framecraft - hook motion in the first 2 seconds, dead frames, cut rhythm, cut-to-sound sync, text contrast - and build A/B hook variants. Use for hook reviews, pacing problems or planning a live test. It never predicts views. To invent or write hooks before rendering use hook-lab.
---

# Structure gate

Every forecast is `UNVERIFIED`. Never report expected views or watch time from this gate, and never present its thresholds as platform data.

```bash
framecraft structure master.mp4 --timeline timeline.json
framecraft structure master.mp4 --json
framecraft structure --matrix examples/hook_axes.json --suite general_creative
framecraft copy commercial_brand --text "the hook line"
```

## What is measured

| Check | Default |
|---|---|
| Share of moving frames in the first 2 s | at least 60% |
| First motion | within 0.25 s |
| Static run | none over 1.0 s |
| Shot length variation (CV) | at least 0.15, at least 3 shots |
| Cuts that land on a sound | at least 50%, and 15 points above chance |
| Text contrast per layer: top, center, bottom | at least 4.5 on the finished film |

`sync_evidence: by_construction` means the sound was synthesized from the cuts. Do not quote that score as a sign of quality.
A still picture inside a cut with `"camera": "locked"` (tripod, slide) is a warning. Set it only when that is what was filmed.

`INCOMPLETE` means nothing failed but something was not measured. Give `--timeline` for exact cuts and text. Change limits with `--policy policy.json`; for a one-take film set `{"min_shots": 1}`.

## Fix order

1. Hook: start in the middle of the action. The first frame must already hold the subject.
2. Dead frames: cut them.
3. Rhythm: vary shot length by content, long for a reveal, short for a detail. Do not cut only to raise the number.
4. Sync: move the sound to the cut, not the cut to the sound, unless music leads.

## Live test

1. Matrix: the first value of each axis is the control, and each variant changes one axis.
2. Fix the metric, sample size and end date before publishing.
3. Same audience, time slot and caption. Change nothing during the test.
4. Report the raw counts. A difference smaller than the noise is "no effect found".
