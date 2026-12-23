"""How framecraft/audio/voices/female_tw.npz was made. For maintainers; FrameCraft never runs this.

  python tools/voice_make.py take --model MODEL --voice female_zh --sentence 1 --take 0 --seed 77 --out first.npz
  python tools/voice_make.py take --model MODEL --voice first.npz --sentence 4 --take 1 --seed 177 --out second.npz
  python tools/voice_make.py accent --model MODEL --voice second.npz --taiwan CV_ZH_TW --mainland CV_ZH_CN --amount 2 --out female_tw.npz

take: the synthetic voice female_zh speaks a sentence, and its own sound becomes the prompt of the next voice. Of 24 takes each time (8 sentences,
3 takes) the ones that sound most like Taiwan were tried on 12 other sentences. accent: the speaker vector that the language model hears moves by
the difference between the mean of about 300 Taiwan and 300 Mainland speakers. A mean of hundreds is nobody's voice, no recording is kept, and the
vector that decides the timbre stays the one of the synthetic voice. MODEL is a full copy of gnehs/BreezyVoice-ONNX.
"""
from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "framecraft/audio"), str(Path(__file__).resolve().parent)]
from breezy_runner import MEL, WIDTH, Breezy  # noqa: E402

SENTENCES = (
    "下午我去巷口買了一杯冰豆漿，順便跟老闆聊了幾句。", "最近天氣變化很大，大家出門要記得帶一把雨傘。",
    "這道菜的做法很簡單，只要把材料切好放進鍋子裡就可以了。", "我們家的小狗每天都會坐在門口，等我下班回來。",
    "昨天晚上我看了一部很好看的電影，看完以後覺得很感動。", "如果你有空的話，星期六早上可以跟我們一起去騎腳踏車。",
    "其實我也不太清楚，不過等一下可以幫你問問看。", "他說話的聲音很溫柔，聽起來讓人覺得很舒服。")
SPEAKERS = 300


def voice(model: Breezy, name: str) -> dict:
    if not name.endswith(".npz"):
        return model.voice(name)
    with np.load(name, allow_pickle=False) as f:
        v = {k: f[k].tolist() if f[k].dtype.kind == "i" else f[k].astype(np.float32) for k in f.files}
    return v | {"prompt_frames": v["feat"].shape[1]}


def save(out: Path, v: dict) -> None:
    np.savez_compressed(out, prompt_text=np.array(v["prompt_text"], np.int32), prompt_speech_token=np.array(v["prompt_speech_token"], np.int32),
                        llm_spk=np.array(v["llm_spk"], np.float32), embedding=np.array(v["embedding"], np.float32), feat=np.asarray(v["feat"], np.float16))


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x)


def mean_speaker(rows, elsewhere, model: Path) -> np.ndarray:
    """Mean speaker vector of people who say that they were born in the place, one recording each."""
    import onnxruntime as ort
    import torch
    import torchaudio.compliance.kaldi as kaldi
    from voice_accent import RATE, sound
    net, seen, vectors = ort.InferenceSession(str(model / "campplus.onnx"), providers=["CPUExecutionProvider"]), set(), []
    for who, accent, _, data in rows:
        if who in seen or "出生地" not in accent or elsewhere.search(accent):
            continue
        seen.add(who)
        x = sound(io.BytesIO(data))[:RATE * 8]
        if len(x) > RATE:
            f = kaldi.fbank(torch.from_numpy(x)[None], num_mel_bins=80, dither=0, sample_frequency=RATE)
            vectors.append(unit(net.run(None, {net.get_inputs()[0].name: (f - f.mean(0, keepdim=True))[None].numpy()})[0].ravel()))
        if len(seen) >= SPEAKERS:
            break
    return np.mean(vectors, 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("take", "accent"))
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--voice", required=True, help="a voice of the model, or a file from this program")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sentence", type=int, default=0)
    ap.add_argument("--take", type=int, default=0)
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--taiwan", type=Path)
    ap.add_argument("--mainland", type=Path)
    ap.add_argument("--amount", type=float, default=2.0)
    a = ap.parse_args()
    model = Breezy(a.model)
    v = voice(model, a.voice)
    if a.step == "take":
        text, rng = SENTENCES[a.sentence], np.random.default_rng([a.take, a.sentence, a.seed])
        tokens = model.tokens(text, v, rng)
        if not tokens:
            sys.exit("this take has no end; choose another one")
        v = v | {"feat": model.mel(tokens, v, rng).reshape(MEL, -1), "prompt_text": model.tokenizer.encode(text), "prompt_speech_token": tokens}
    else:
        from voice_accent import ELSEWHERE, mainland, taiwan
        move = mean_speaker(taiwan(a.taiwan), ELSEWHERE["zh-TW"], a.model) - mean_speaker(mainland(a.mainland), ELSEWHERE["zh-CN"], a.model)
        affine = np.fromfile(a.model / "spk_affine.f32", "<f4")
        weight, bias = affine[:WIDTH * 192].reshape(WIDTH, 192), affine[WIDTH * 192:]
        v = v | {"llm_spk": weight @ unit(unit(np.array(v["embedding"])) + a.amount * move) + bias}
    save(a.out, v)
    return 0


if __name__ == "__main__":
    sys.exit(main())
