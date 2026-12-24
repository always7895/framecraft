"""Choose the default voice by measurement: Taiwan Mandarin or not, and is every word understood. For maintainers; FrameCraft never runs this.

  python tools/voice_accent.py features --taiwan CV_ZH_TW --mainland CV_ZH_CN --out WORK     recordings to numbers
  python tools/voice_accent.py train --out WORK                                              accent classifier, tested on speakers it never heard
  python tools/voice_accent.py judge --out WORK --samples DIR [--asr MODEL]                  DIR/<candidate>/<NN>.wav, spoken from SENTENCES

Needs torch, transformers, scikit-learn, scipy, pyarrow, soundfile, opencc-python-reimplemented and faster-whisper. Runs on the CPU.
Speech: Common Voice zh-TW 25 and zh-CN 22 (CC0-1.0). Sound features: TencentGameMate/chinese-hubert-base (MIT). Nothing about a speaker is written
to the report: only counts and rates.

Both limits below were fixed before the first candidate was scored. Speech recognition alone does not count: it also understands a wrong accent.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import sys
import tarfile
import time
import unicodedata
from collections import defaultdict
from functools import cache
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"  # torch with more threads hung on a busy Windows machine; read when torch is imported

import numpy as np  # noqa: E402
from scipy.signal import butter, resample_poly, sosfilt  # noqa: E402  # first: importing it after a speech model was loaded hangs on Windows

MAX_CER = 0.10          # share of wrong characters, all sentences together
MIN_TAIWAN = 0.80       # mean probability over the sentences
MIN_SENTENCES = 0.80    # share of sentences above 0.5
HUBERT = "TencentGameMate/chinese-hubert-base"
LAYERS = (4, 8, 12)
PER_SPEAKER = 3
RATE = 16000
ELSEWHERE = {"zh-TW": re.compile("中國|大陸|香港|澳門|馬來|新加坡|国|港"), "zh-CN": re.compile("台湾|台灣|臺灣|香港|澳门|马来|新加坡|tai", re.I)}
SENTENCES = (
    "今天早上下了一場大雨，路上的車子開得特別慢。",
    "這家小店開了二十年，老闆每天四點就起床準備。",
    "把手機放在桌上，先花三分鐘想清楚你要說什麼。",
    "很多人以為拍影片要買很貴的相機，其實不用。",
    "我們先看第一個步驟，等一下再回頭看細節。",
    "他把剩下的水倒進杯子裡，慢慢喝完才開口說話。",
    "這個週末如果沒有下雨，我想去山上走一走。",
    "孩子們在院子裡跑來跑去，笑聲傳得很遠。",
    "你有沒有發現，睡得好的時候做事情特別順利？",
    "請把燈關掉，房間暗下來以後畫面會比較清楚。",
    "熱水沖下去的那一刻，整個廚房都是香味。",
    "開會之前先把重點寫下來，可以省下一半的時間。",
    "這條路走到底右轉，就會看到一間紅色的郵局。",
    "他花了三個月學會做麵包，現在每天早上都自己烤。",
    "如果只能改一件事情，我會先把開頭剪短一點。",
    "晚上的風有點涼，出門記得多帶一件外套。",
    "這本書不厚，可是每一頁都值得慢慢讀。",
    "下課以後同學一起去吃冰，聊到天黑才回家。",
    "先試試看最簡單的方法，真的不行再換別的。",
    "謝謝你看到最後，我們下一次再見。",
)


@cache
def script(way: str):
    import opencc
    return opencc.OpenCC(way)


def spoken(text: str) -> str:
    """Characters that are compared: Traditional script, no punctuation, no spaces."""
    text = script("s2t").convert(script("t2s").convert(unicodedata.normalize("NFKC", text))).casefold()
    return "".join(c for c in text if c.isalnum())


def distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def sound(source) -> np.ndarray:
    import soundfile as sf
    x, rate = sf.read(source, dtype="float32", always_2d=True)
    x = x.mean(1)
    if rate != RATE:
        g = np.gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g).astype(np.float32)
    on = np.flatnonzero(np.abs(x) > np.abs(x).max(initial=0) * 0.03)
    return x[on[0]:on[-1] + 1] if len(on) else x[:0]


def phone(x: np.ndarray, rng) -> np.ndarray:
    """A random band, some noise and a level, so that the classifier cannot tell the two collections apart by their microphones."""
    x = sosfilt(butter(2, [rng.uniform(40, 200), rng.uniform(3400, 7600)], "band", fs=RATE, output="sos"), x)
    x = x / (np.abs(x).max() + 1e-6)
    return (x + rng.standard_normal(len(x)) * 10 ** rng.uniform(-4, -2)).astype(np.float32)


class Hubert:
    def __init__(self):
        import torch
        from transformers import HubertModel
        self.torch, self.net = torch, HubertModel.from_pretrained(HUBERT).eval()

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Mean and spread over time of three layers."""
        x = x[:RATE * 10]
        x = (x - x.mean()) / (x.std() + 1e-6)
        with self.torch.inference_mode():
            h = self.net(self.torch.from_numpy(x.astype(np.float32))[None], output_hidden_states=True).hidden_states
        return np.concatenate([np.concatenate([h[i][0].mean(0).numpy(), h[i][0].std(0).numpy()]) for i in LAYERS]).astype(np.float32)


def taiwan(folder: Path):
    """(speaker, accent field, text, sound bytes)"""
    import pyarrow.parquet as pq
    for f in sorted(folder.rglob("*.parquet")):
        for batch in pq.ParquetFile(f).iter_batches(64, columns=["audio", "client_id", "accents", "sentence"]):
            for r in batch.to_pylist():
                yield r["client_id"], r["accents"] or "", r["sentence"], r["audio"]["bytes"]


def mainland(folder: Path):
    rows = {}
    for f in folder.rglob("*.tsv"):
        with open(f, encoding="utf-8", newline="") as h:
            rows |= {r["path"]: r for r in csv.DictReader(h, delimiter="\t", quoting=csv.QUOTE_NONE)}
    for f in sorted(folder.rglob("*.tar")):
        with tarfile.open(f) as t:
            for m in t:
                if r := rows.get(m.name.rsplit("/", 1)[-1]):
                    yield r["client_id"], r.get("accents") or "", r["sentence"], t.extractfile(m).read()


def features(a) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import torch
    torch.set_num_threads(1)
    net = Hubert()
    for name, rows in (("zh-TW", taiwan(a.taiwan)), ("zh-CN", mainland(a.mainland))):
        if (a.out / f"{name}.npz").is_file():
            continue
        rng = np.random.default_rng(0)
        taken, picked, others = defaultdict(int), [], 0
        for who, accent, _, data in rows:
            if ELSEWHERE[name].search(accent):  # says they learned to speak somewhere else
                others += 1
            elif taken[who] < PER_SPEAKER:
                taken[who] += 1
                picked.append((who, data))
        rng.shuffle(picked)
        picked = picked[:a.clips]
        seeds = rng.integers(1 << 31, size=len(picked))

        def one(job):
            (who, data), seed = job
            x = sound(io.BytesIO(data))
            return (who, net(x), net(phone(x, np.random.default_rng(seed)))) if len(x) > RATE else None
        begin, done = time.time(), []
        with ThreadPoolExecutor(7) as pool:
            for i, r in enumerate(pool.map(one, zip(picked, seeds)), 1):
                done += [r] if r else []
                if i % 100 == 0:
                    print(f"{name} {i}/{len(picked)} {time.time() - begin:.0f} s", file=sys.stderr, flush=True)
        ids = {w: i for i, w in enumerate(sorted({r[0] for r in done}))}
        np.savez(a.out / f"{name}.npz", speaker=[ids[r[0]] for r in done], clean=np.stack([r[1] for r in done]), phone=np.stack([r[2] for r in done]))
        print(json.dumps({"set": name, "clips": len(done), "speakers": len(ids), "left_out_by_accent_field": others, "seconds": round(time.time() - begin)}), flush=True)


def train(a) -> None:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sets = [np.load(a.out / f"{n}.npz") for n in ("zh-CN", "zh-TW")]
    split = {}
    for label, d in enumerate(sets):  # 70% of the speakers to learn, 15% to choose the strength, 15% to test
        order = np.random.default_rng(label).permutation(d["speaker"].max() + 1)
        place = np.empty(len(order), int)
        place[order] = np.digitize(np.arange(len(order)) / len(order), [0.7, 0.85])
        split[label] = place[d["speaker"]]

    def part(k, kind):
        return np.concatenate([d[kind][split[i] == k] for i, d in enumerate(sets)]), np.concatenate([np.full((split[i] == k).sum(), i) for i in range(2)])
    (x1, y), (x2, _) = part(0, "clean"), part(0, "phone")
    x, y = np.concatenate([x1, x2]), np.concatenate([y, y])
    best = None
    for c in (1e-5, 1e-4, 1e-3, 1e-2):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, class_weight="balanced")).fit(x, y)
        v, vy = part(1, "clean")
        auc = roc_auc_score(vy, m.decision_function(v))
        if best is None or auc > best[0]:
            best = auc, c, m
    _, c, m = best
    report = {"strength": c, "features": HUBERT, "layers": LAYERS, "train_clips": len(y) // 2}
    for k, name in ((1, "validation"), (2, "test")):
        for kind in ("clean", "phone"):
            v, vy = part(k, kind)
            p = m.predict_proba(v)[:, 1]
            who = np.concatenate([d["speaker"][split[i] == k] + i * 10**6 for i, d in enumerate(sets)])
            by = [(vy[who == w][0], p[who == w].mean()) for w in np.unique(who)]
            report[f"{name}_{kind}"] = {"clips": len(vy), "speakers": len(by), "accuracy": round(float(((p > 0.5) == vy).mean()), 4), "auc": round(float(roc_auc_score(vy, p)), 4),
                                        "taiwan_found": round(float((p[vy == 1] > 0.5).mean()), 4), "mainland_found": round(float((p[vy == 0] <= 0.5).mean()), 4),
                                        "speaker_accuracy": round(float(np.mean([(q > 0.5) == t for t, q in by])), 4),
                                        "mainland_speakers_over_limit": round(float(np.mean([q >= MIN_TAIWAN for t, q in by if t == 0])), 4),
                                        "taiwan_speakers_over_limit": round(float(np.mean([q >= MIN_TAIWAN for t, q in by if t == 1])), 4)}
    scaler, lr = m[0], m[1]
    np.savez(a.out / "accent.npz", weight=lr.coef_[0] / scaler.scale_, bias=lr.intercept_[0] - (lr.coef_[0] * scaler.mean_ / scaler.scale_).sum())
    (a.out / "accent.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps(report, indent=1))


@cache
def recognizer(name: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=4)


def hear(name: str, x: np.ndarray) -> str:
    return "".join(s.text for s in recognizer(name).transcribe(x, language="zh", beam_size=5, condition_on_previous_text=False)[0])


def judge(a) -> None:
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    other = ProcessPoolExecutor(1, get_context("spawn"))  # the OpenMP of torch and the one of CTranslate2 lock each other up in one process
    m, net = np.load(a.out / "accent.npz"), Hubert()
    known = json.loads((a.out / "judge.json").read_text(encoding="utf-8")) if (a.out / "judge.json").is_file() else {}
    texts = SENTENCES if a.texts is None else tuple(a.texts.read_text(encoding="utf-8").split())
    for folder in sorted(x for x in a.samples.iterdir() if x.is_dir() and x.name not in known):
        clips = [sound(folder / f"{i:02d}.wav") for i in range(len(texts))]
        chance = np.array([1 / (1 + np.exp(-(net(x) @ m["weight"] + m["bias"]))) for x in clips])
        r = {"taiwan": round(float(chance.mean()), 4), "sentences_over_half": round(float((chance > 0.5).mean()), 4)}
        wrong, heard = 0, []
        for i in range(0, len(texts), 5):  # five sentences fill one window of the model, which takes as long for one
            x = np.concatenate([y for c in clips[i:i + 5] for y in (c, np.zeros(RATE // 2, np.float32))])
            heard.append(other.submit(hear, a.asr, x).result())
            wrong += distance(spoken("".join(texts[i:i + 5])), spoken(heard[-1]))
        r["cer"] = round(wrong / len(spoken("".join(texts))), 4)
        r["passes"] = r["cer"] <= MAX_CER and r["taiwan"] >= MIN_TAIWAN and r["sentences_over_half"] >= MIN_SENTENCES
        known[folder.name] = r | {"taiwan_by_sentence": [round(float(p), 3) for p in chance], "heard": heard}
        print(folder.name, json.dumps(r), flush=True)
        (a.out / "judge.json").write_text(json.dumps(known, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("features", "train", "judge"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--taiwan", type=Path)
    ap.add_argument("--mainland", type=Path)
    ap.add_argument("--clips", type=int, default=3000, help="of each collection")
    ap.add_argument("--samples", type=Path)
    ap.add_argument("--texts", type=Path, help="other sentences, one per line; default: SENTENCES")
    ap.add_argument("--asr", default="phate334/Breeze-ASR-25-int8-CT2")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    {"features": features, "train": train, "judge": judge}[a.step](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
