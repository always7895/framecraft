---
name: creator-visual-grammar
description: Configure WCAG-compliant popping captions, frame-conserving transitions, LUT/grain looks, split-screen/PiP compositing, and deterministic CPU motion graphics in FrameCraft.
---

# Visual grammar

Every visual effect must answer a viewer question (where to look, what changed, who speaks). Remove any effect without a clear narrative reason.

```bash
framecraft assemble timeline.json --out film.mp4 --voice voice.wav --words words.json --caption-style bold_pop
framecraft compose pip talk.mp4 screen.mp4 --out both.mp4 --seconds 3 --corner top-right
framecraft compose split talk.mp4 chart.png --out half.mp4 --seconds 3
framecraft fx examples/fx_scene.json --out fx.mp4
framecraft manim examples/manim_bars.json --out chart.mp4
framecraft lint-rules --all
```

## Rules & boundaries

- Captions: `bold_pop` expands to `backing: outline`, `word_motion: pop`, `size: 0.085`; sibling fields override. Contrast must stay `>= 4.5` on every encoded frame (fix color or backing, never weaken the threshold).
- Transitions (`flash`, `zoom`, `whip`, `dissolve`, `slide`, 2 to 12 frames) conserve timeline length and cut alignment; use at most one or two kinds per film.
- Look (`warm_film`, `cool_tech`, `mono`, or custom `.cube` whose licence you verify yourself) and `grain` (`0..3`) never excuse static frames.
- Composited stills (`compose pip`/`split`) get computed push-in recorded as `motion_evidence: synthetic`; never present synthetic motion as filmed camera movement.
- `FLASH_LIMIT`: never exceed 3 flashes per second (WCAG 2.3.1); remove strobing rather than shrinking it.
- Deterministic shaders (`fx`/`web_renderer`): every frame must be a pure function of frame index (`Date`, `Math.random`, `requestAnimationFrame`, `useFrame` are banned and caught by `framecraft lint-rules`).
