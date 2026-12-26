---
name: creator-visual-grammar
description: Editorial judgment for captions, transitions, looks, behind-subject layering, and deterministic motion graphics in ReelForge.
---

# Visual grammar (irreducible judgment rules)

Every visual effect must answer a viewer question (where to look, what changed, who speaks). Remove effects without a narrative reason.

```bash
reelforge assemble timeline.json --out film.mp4 --caption-style bold_pop
reelforge lint-rules --all
```

## Judgment boundaries

- Fix failing caption contrast by adjusting color or backing (`box`, `edge_band`, `clean_shadow`, `outline`); never weaken WCAG gates. Keep karaoke accessibility captions on `layer="top"`; reserve `behind_subject` for decorative display titles over verified mattes.
- Use at most one or two transition kinds per film; prefer frame-conserving `Cut.speed_ramp` and `Cut.enter` over gratuitous flash/glitch.
- Verify the license of any custom `.cube` LUT before commercial use; color grading and grain never excuse static frames.
- Never present computed push-in (`motion_evidence: synthetic`) as filmed camera movement.
- Run `reelforge lint-rules` to enforce prompt hygiene and deterministic pure-function shader rules mechanically.
