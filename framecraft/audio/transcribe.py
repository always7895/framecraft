"""A recording to words.json, for films that have no script. Runs on the processor of this machine; nothing is uploaded.

  framecraft transcribe FILM.mp4 --out DIR [--language zh] [--model small|breeze-asr-25|FOLDER] [--yes]

Writes words.json, which clip, trim-silence and assemble take with --words, and words.srt. The text is what the machine heard and nobody has read it:
words.json says "text_source": "recognized". Correct it before viewers see it. The last model is made for the Mandarin of Taiwan and writes
Traditional characters. Needs faster-whisper. Measured error rates: docs/VOICE.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

from framecraft import memory
from framecraft.backends.base import BackendError
from framecraft.media import atomic_write_json
from framecraft.post.subtitles import srt

from .asr import RATE, FasterWhisperAligner, samples
from .words import Word, Words, align_script_to_asr_words, spoken

QUIET = 0.003  # a peak below -50 dBFS is no speech


class Model(NamedTuple):
    repo: str
    revision: str
    megabytes: int
    licence: str
    note: str


MODELS = {
    "small": Model("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", 486, "MIT", "OpenAI Whisper small, converted by Systran"),
    "breeze-asr-25": Model("phate334/Breeze-ASR-25-int8-CT2", "94e2fbe7140d7b8094e47352ad0e8a338c4317c6", 1564, "Apache-2.0",
                           "MediaTek Research Breeze-ASR-25, converted by a third party, phate334"),
}


def folder(name: str, agreed: bool) -> str:
    """The folder of a model. A named one is pinned to one revision and downloaded once, after somebody agreed."""
    if name not in MODELS:
        if not (Path(name) / "model.bin").is_file():
            raise ValueError(f"--model is {', '.join(MODELS)} or a folder with a CTranslate2 model")
        return name
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    m = MODELS[name]
    files = {"repo_id": m.repo, "revision": m.revision, "allow_patterns": ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]}
    try:
        found = snapshot_download(**files, local_files_only=True)
        if (Path(found) / "model.bin").is_file():
            return found
    except LocalEntryNotFoundError:
        pass
    print(f"{name}: {m.note}. {m.megabytes} MB from https://huggingface.co/{m.repo}, licence {m.licence}", file=sys.stderr)
    if not agreed and (not sys.stdin.isatty() or input("Download? [y/N] ").strip().lower() not in ("y", "yes")):
        raise BackendError("nothing was downloaded; agree with --yes")
    return snapshot_download(**files)


def load(name: str, agreed: bool):
    if not FasterWhisperAligner.installed():
        raise BackendError(f'faster-whisper is not installed: "{sys.executable}" -m pip install faster-whisper')
    from faster_whisper import WhisperModel
    try:
        return WhisperModel(folder(name, agreed), device="cpu", compute_type="int8")
    except (BackendError, ValueError):
        raise
    except Exception as e:  # no network, a broken file
        raise BackendError(f"the speech model {name} does not load: {type(e).__name__}: {e}"[:400]) from e


def recognize(model, sound: np.ndarray, language: str | None = None) -> Words:
    """What is said in the sound, and when. Raises when nobody speaks: a speech model invents words in silence."""
    if np.abs(sound).max(initial=0) < QUIET:
        raise ValueError("the recording is silent")
    seconds, out, at = len(sound) / RATE, [], 0.0
    parts, _ = model.transcribe(sound, language=language, word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
    for n, p in enumerate(parts):
        heard = [(w.word, float(w.start), float(w.end)) for w in p.words or () if spoken(w.word)]
        if not heard:
            continue
        begin, end = max(at, min(a for _, a, _ in heard)), min(seconds, max(b for _, _, b in heard))
        if end - begin < 0.05:  # outside the recording, or on top of the part before
            continue
        words: list[Word] = align_script_to_asr_words(" ".join(p.text.split()), heard, f"s{n:04d}", begin, end)
        out += words
        at = words[-1].end_s
    if not out:
        raise ValueError("no speech was found in the recording")
    return Words(timing_source="faster_whisper", text_source="recognized", words=tuple(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft transcribe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("media", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--language", help="such as zh or en; default: the model decides from the first 30 seconds")
    ap.add_argument("--model", default="small", help=f"{', '.join(MODELS)}, or a folder with a CTranslate2 model")
    ap.add_argument("--yes", action="store_true", help="agree to the download of the model")
    memory.add_option(ap)
    a = ap.parse_args(argv)
    try:
        memory.use(a.memory_profile)
        if not a.media.is_file():
            raise ValueError(f"missing {a.media.name}")
        if there := [f for f in ("words.json", "words.srt") if (a.out / f).exists()]:
            raise ValueError(f"{a.out} already holds {' and '.join(there)}, perhaps with your corrections; choose another folder")
        sound = samples(a.media)  # before the model, which may be a long download
        words = recognize(load(a.model, a.yes), sound, a.language)
        a.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(a.out / "words.json", words.model_dump(mode="json"))
        (a.out / "words.srt").write_text(srt(words), encoding="utf-8", newline="\n")
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"files": ["words.json", "words.srt"], "words": len(words.words), "model": a.model, "text_source": "recognized",
                      "note": "recognized by a machine; read and correct the text before you publish it"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
