---
name: image-keyframe-craft
description: Create and check start and end frames for AI video with framecraft. Use when making keyframes, editing a still into its end frame, keeping people, objects and light consistent between shots, or fixing a video that drifts, morphs or ignores its end frame.
---

# Keyframes

A video model interpolates. If the two frames disagree on anything except the motion, the clip will morph.

```bash
framecraft plan comfy_local still.json
framecraft plan custom examples/job_comfy_custom.json   # your own ComfyUI workflow
framecraft lock start.png end.png
framecraft plan comfy_remote shot.json
```

A still job is `{"id": "k1", "project": "demo", "kind": "image", "prompt": "...", "width": 720, "height": 1280}`.

## Order of work

1. Write what changes between start and end in one sentence, with its cause: "the cup fills because tea pours from the spout".
2. Make the start frame. Reject it unless subject count, hands, text and horizon are right at 100% zoom.
3. Derive the end frame by editing the start frame (`kind: image_edit` with `edit_from`), never from a fresh prompt.
4. Compare the pair: same camera, lens, light direction, wardrobe, props. Only the named change differs.
5. Lock both, then plan the shot at the exact size of the stills.

## Prompt order

Subject and count, action state, place, camera height and lens, light direction and quality, materials. Leave out quality words such as "8K" or "masterpiece".

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| Object morphs midway | End frame is a different object | Edit the start frame instead |
| End frame is missed | Too much change for the length | Halve the change or add a middle frame |
| Nothing moves | Frames are nearly equal, or no cause in the prompt | Name the force: wind, gravity, a hand |
| Printed text melts | Text passes through the video model | Use a 3D render, or keep the label still and front-facing |

Use a real person's face only with consent. Record who gave it and when.
