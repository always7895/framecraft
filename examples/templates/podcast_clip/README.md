# podcast_clip

```bash
framecraft autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

`voice_1.flac` to `voice_3.flac` are made by a program, not by a person: the speech synthesizer Flite, voice `slt`, run through FFmpeg:

```bash
ffmpeg -f lavfi -i "flite=text='Start in the middle.':voice=slt" -ar 24000 voice_1.flac
```

Silence at both ends was cut off. The FrameCraft contributors dedicate the texts and these three recordings to the public domain under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
Put your own recording in `audio_path` and your own words in `text`. The word times are estimated unless faster-whisper is installed.

`voice_1.flac` 至 `voice_3.flac` 為程式合成語音（Flite，經 FFmpeg 執行），不是真人錄音，以 CC0 1.0 釋出。換成你的錄音時，改 `audio_path` 與 `text`。
