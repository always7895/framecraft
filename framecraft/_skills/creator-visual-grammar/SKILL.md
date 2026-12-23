---
name: creator-visual-grammar
description: Use captions that pop word by word, outlined text, transitions, colour tables, film grain, split screen and picture in picture in framecraft, within WCAG contrast 4.5 and the flash limit of WCAG 2.3.1. Use when a short film should look like an edited creator video, or when somebody asks for a caption style, transition or colour look.
---

# Visual grammar

Every effect answers a question of the viewer: where do I look, what changed, who speaks. An effect without an answer goes out.

## Captions

In a brief: `"voiceover": {"captions": {"preset": "bold_pop"}}`. On a finished timeline:

```bash
framecraft assemble timeline.json --out film.mp4 --voice voice.wav --words words.json --caption-style bold_pop
```

- `bold_pop` is `backing: outline`, `word_motion: pop` and `size: 0.085`. Fields next to it win, such as `"size": 0.11`.
- `outline` is a hard, opaque line around the letters. When it is thinner than about 4 px the picture behind counts too; use a larger size on small films.
- `word_motion: pop` needs karaoke captions. The word grows for four frames; its room is reserved, so lines do not jump.
- Two languages: `second_line` of a voiceover segment. It stands still under the captions, because nobody timed its words.
- Contrast is 4.5 or better in every frame of the encoded film, the frames of the pop included (`karaoke_pop` in the report). An error means: change the colour or the backing, never the limit.

## Transitions

`"transition": {"kind": "whip", "frames": 6}` on the shot that begins, 2 to 12 frames, instead of `enter`.

| Kind | Says | Needs from the clip before |
|---|---|---|
| `flash` | a new beat | nothing |
| `zoom` | closer, the same subject | nothing |
| `whip` | elsewhere, at the same time | nothing |
| `dissolve` | time passes | as many frames behind its cut as the transition has |
| `slide` | the next item of a list | the same |

Cuts, sound and length stay where they are. A clip that is too short is an error; it is never held. Most cuts need no transition: one or two kinds per film.

## Colour and grain

`"look": {"lut": "warm_film", "grain": 1.0}` on a brief or timeline. `lut`: `warm_film`, `cool_tech`, `mono` or your own `.cube`; check its licence yourself, it is not in `provenance.json`. `grain` 0 to 3. It does not hide a still picture from the gates, and it is not meant to.

## Two pictures in one

```bash
framecraft compose pip talk.mp4 screen.mp4 --out both.mp4 --seconds 3 --corner top-right
framecraft compose split talk.mp4 chart.png --out half.mp4 --seconds 3
```

The result is an ordinary silent clip: use it as `source`. A picture gets a slow push-in. That is computed motion, recorded as `motion_evidence: synthetic`; do not sell it as filmed movement.

## Before delivery

```bash
framecraft vqa film.mp4 --timeline film.timeline.json
framecraft structure film.mp4 --timeline film.timeline.json
```

`FLASH_LIMIT`: more than three flashes in a second can cause seizures. Remove the strobe; do not make it smaller until the gate is quiet.
Order inside the engine: decode, transition, colour table, grain, text, encode. Complete examples: `examples/templates/tech_kinetic/brief.json`, `examples/templates/data_shock/brief.json`.
