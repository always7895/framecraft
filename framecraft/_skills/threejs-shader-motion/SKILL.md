---
name: threejs-shader-motion
description: Make deterministic motion graphics on the CPU with framecraft, using Three.js/GLSL scenes, GLB models, Remotion or Manim charts. Use for light, particle or caustic effects, turntables of a 3D model, title clips, data charts and math animation in 9:16 or 16:9.
---

# Programmatic motion

Same spec and frame give the same pixels on one machine. No GPU, no credits, no network.

```bash
framecraft fx examples/fx_scene.json
framecraft fx examples/fx_scene.json --out fx.mp4
framecraft manim examples/manim_bars.json
framecraft manim examples/manim_bars.json --out chart.mp4
```

## Choose

- Light, particles, object turntable: `fx`. Fields are in `framecraft/backends/threejs_fx.py`.
- Own model: `"subject": {"glb": "model.glb", "glb_sha256": "..."}`. Self-contained GLB only, no Draco or KTX2, static pose.
- Path-traced light on a model: Blender (see cloud-video-production), not `fx`.
- Chart, steps, formula: `manim`. Kinds: bars, line, steps, formula (needs LaTeX). Put the data source in `source`.
- React timeline with the same shaders: `framecraft/backends/web_renderer/remotion_template/package.json`. Check the Remotion license first.

## Rules

1. Everything is a function of the frame index. Never use `Date`, `Math.random`, `requestAnimationFrame` or `useFrame`.
2. One idea per clip: one subject, one light change, one camera move.
3. Effects support the subject. Start at the defaults, then lower: if the first thing you notice is particles, reduce them.
4. Captions: at most one per position at a time. The backing for WCAG 4.5 is computed; do not set it.
5. Changing a shader: render frames 0, middle and last twice, in different order, and compare hashes.
6. Look at frames at 100% before the full render. Check edges, banding and text.
