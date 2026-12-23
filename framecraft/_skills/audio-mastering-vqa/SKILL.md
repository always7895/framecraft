---
name: audio-mastering-vqa
description: Master the sound of a finished video and run the framecraft technical gate for loudness, true peak, mono loss, frozen backgrounds, static, black or duplicate frames, size and frame rate. Use before delivering any film, or when a platform or phone makes the sound quiet, distorted or hollow.
---

# Sound master and technical gate

```bash
framecraft vqa master.mp4 --size 1080x1920 --fps 24
framecraft vqa master.mp4 --size 1080x1920 --fps 24 --timeline timeline.json --json
framecraft vqa encoded.mp4 --ref master.mp4 --size 1080x1920
```

## Targets (defaults of `framecraft/qa/vqa_gate.py`)

Integrated loudness -16 to -13 LUFS. True peak at most -1 dBTP. Mono loss at most 4.5 LU. Check the platform's own spec first.

## Two-pass loudness

```bash
ffmpeg -i mix.wav -af loudnorm=I=-14:TP=-1.5:LRA=11:print_format=json -f null -
ffmpeg -i mix.wav -af loudnorm=I=-14:TP=-1.5:LRA=11:measured_I=A:measured_TP=B:measured_LRA=C:measured_thresh=D:offset=E:linear=true -ar 48000 out.wav
```

Fill A to E from the first pass. Pass `out.wav` as `audio` of the timeline. It must be as long as the film, within 0.1 s; otherwise assembly stops with `AudioDurationMismatchError`. Set `audio_loop` to true only for background music without a voice.

## Voice over music

```bash
framecraft assemble timeline.json --out film.mp4 --voice voice.wav --words words.json
framecraft subtitles words.json --out subtitles
```

The audio of the timeline steps back while the voice speaks; `ducked_db` in the output is the measured reduction. 8 to 15 dB is a usual range.

## Mix order

1. Voice, then the one sound the shot is about, then ambience, then music. Mute any layer you do not miss.
2. Put an impact on the frame where it is seen, not near it.
3. High-pass everything except impacts and bass at about 80 Hz.
4. Mono loss too high: narrow or replace the widest layer. Do not just raise the level.

## Comparing with a reference

`--ref` is for the same film in another file. It fails when frames differ (SSIM, PSNR), the brightness shifts or flickers, or the sound differs in level, delay, length or content. A reference without sound gives a warning: the sound was not compared. The limits are uncalibrated starting points in `Thresholds`.

## Reading a FAIL

- static: extend real motion or cut earlier. Do not add fake zoom to a dead shot.
- background frozen: a still picture stands behind a moving subject. Render the background with motion, or add real parallax. For a tripod or slide shot set `"camera": "locked"` on its cut and pass `--timeline`; it then only warns.
- duplicate frames: usually a frame-rate conversion. Re-export at the source rate.
- loudness fine but peak high: use a limiter at -1.5 dBTP, not a lower fader.

A PASS covers what is measured. Watch the film once at 100% with sound, and once muted.
