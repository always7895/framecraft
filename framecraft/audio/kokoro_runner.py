"""Runs inside the separate Python environment that has kokoro. FrameCraft starts this file as a program and never imports it.

Input: JSON on stdin with text, voice, speed and out. Output: a 24 kHz mono WAV.
"""
import json
import sys
import wave


def main() -> None:
    import numpy as np
    from kokoro import KPipeline
    job = json.load(sys.stdin)
    pipeline = KPipeline(lang_code=job["voice"][0], repo_id="hexgrad/Kokoro-82M")  # the first letter of a voice is its language
    parts = [np.asarray(audio, np.float32) for _, _, audio in pipeline(job["text"], voice=job["voice"], speed=job["speed"]) if audio is not None]
    if not parts:
        sys.exit("kokoro returned no sound")
    with wave.open(job["out"], "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(24000)
        f.writeframes((np.clip(np.concatenate(parts), -1, 1) * 32767).astype("<i2").tobytes())


if __name__ == "__main__":
    main()
