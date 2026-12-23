"""Runs inside the environment that "framecraft voice install" made, with onnxruntime and numpy. FrameCraft starts this file and never imports the model.

  python -I breezy_runner.py MODEL_FOLDER

It loads BreezyVoice once and answers until its input ends: one JSON object per line in (text, voice, speed, out), one per line out ({"seconds": ...} or
{"error": ...}). The sound is a 22.05 kHz mono WAV. The same text and voice give the same sound on the same machine.

The steps follow the example of https://huggingface.co/gnehs/BreezyVoice-ONNX (Apache-2.0), rewritten for numpy and the CPU.
"""
import base64
import json
import os
import re
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

RATE, WIDTH, LAYERS, MEL, HOP = 22050, 1024, 14, 80, 256
END = 4096          # speech token that ends a sentence
TOP_K, GUIDANCE, STEPS = 25, 0.7, 10
LONGEST = 40        # characters in one go; the model gets unstable on long input
GAP_S = 0.12        # between two parts of a text
TRIES = 3
PIECES = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")
DIGITS = "零一二三四五六七八九"


def integer(n: int) -> str:
    """1024 -> 一千零二十四"""
    if n == 0:
        return DIGITS[0]
    out = ""
    for unit, name in ((10**12, "兆"), (10**8, "億"), (10**4, "萬")):
        if n >= unit:
            out += integer(n // unit) + name
            n %= unit
            if 0 < n < unit // 10:
                out += DIGITS[0]
    for unit, name in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
        if n >= unit:
            out += DIGITS[n // unit] + name
            n %= unit
            if 0 < n < unit // 10:
                out += DIGITS[0]
    return out[1:] if re.match("一十", out) else out


def readable(text: str) -> str:
    """Digits as Chinese words: the model was trained on text without digits. Only for text that has Chinese characters."""
    if not re.search("[\u4e00-\u9fff]", text):
        return text
    one = lambda s: "".join(DIGITS[int(c)] for c in s)  # noqa: E731

    def number(m: re.Match) -> str:
        whole, part, percent = m[1].replace(",", ""), m[2], m[3]
        digits = len(whole) > 12 or len(whole) > 1 and whole[0] == "0" or not part and len(whole) == 4 and text[m.end():m.end() + 1] == "年"
        said = one(whole) if digits else integer(int(whole))
        return ("百分之" if percent else "") + said + ("點" + one(part) if part else "")
    return re.sub(r"(?<![\d.])(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?([%％])?", number, text)


def parts(text: str) -> list[str]:
    """Sentences, and pieces of long ones, each with something to say."""
    out: list[str] = []
    for sentence in re.findall(r"[^。！？!?；;\n]+[。！？!?；;\n]*", re.sub(r"(?<=[A-Za-z])\. ", ".\n", text)):
        piece = ""
        for clause in re.findall(r"[^，、,：:]+[，、,：:]*", sentence.strip()):
            if piece and size(piece + clause) > LONGEST:
                out.append(piece)
                piece = ""
            piece += clause
        out.append(piece)
    return [p.strip() for p in out if re.search(r"\w", p)]


def size(text: str) -> float:
    return sum(1 if ord(c) > 0x2e80 else 0.3 for c in text)


class Tokenizer:
    """Whisper's multilingual byte pairs."""

    def __init__(self, folder: Path):
        self.ranks = {}
        for line in (folder / "multilingual.tiktoken").read_text(encoding="ascii").splitlines():
            if line:
                raw, rank = line.split()
                self.ranks[base64.b64decode(raw.rstrip("=") + "=" * (-len(raw.rstrip("=")) % 4))] = int(rank)

    def encode(self, text: str) -> list[int]:
        out = []
        for piece in PIECES.findall(text):
            b = [bytes([c]) for c in piece.encode()]
            while len(b) > 1:
                rank, at = min((self.ranks.get(b[i] + b[i + 1], 1 << 30), i) for i in range(len(b) - 1))
                if rank == 1 << 30:
                    break
                b[at:at + 2] = [b[at] + b[at + 1]]
            out += [self.ranks[x] for x in b]
        return out


class Breezy:
    def __init__(self, folder: Path):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        options = ort.SessionOptions()
        options.log_severity_level = 3
        # measured: with the defaults one step of the language model takes 8 times as long on a busy machine
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(name):
            return ort.InferenceSession(str(folder / f"{name}.onnx"), options, providers=["CPUExecutionProvider"])
        self.value = ort.OrtValue.ortvalue_from_numpy
        self.folder, self.tokenizer = folder, Tokenizer(folder / "tokenizer")
        self.speech = np.fromfile(folder / "speech_embedding.f16", "<f2").reshape(-1, WIDTH)
        self.marks = np.fromfile(folder / "sos_task.f32", "<f4").reshape(2, WIDTH)  # start, task
        self.text, self.lm, self.encoder, self.estimator, self.vocoder = map(session, ("text_encoder", "llm_step", "flow_encoder", "flow_estimator", "hift"))
        self.names = [f"{kind}_{i}" for i in range(LAYERS) for kind in ("past_key", "past_value")]
        self.voices: dict[str, dict] = {}

    def voice(self, name: str) -> dict:
        if name not in self.voices:
            own = Path(__file__).with_name("voices") / f"{name}.npz"  # made from the model itself, see docs/VOICE.md
            if own.is_file():
                with np.load(own, allow_pickle=False) as f:
                    v = {k: f[k].tolist() if f[k].dtype.kind == "i" else f[k].astype(np.float32) for k in f.files}
            else:
                v = json.loads((self.folder / "voices" / f"{name}.json").read_text(encoding="utf-8"))
                v["feat"] = np.fromfile(self.folder / "voices" / f"{name}.feat.f16", "<f2").reshape(MEL, -1).astype(np.float32)
            v["prompt_frames"] = v["feat"].shape[1]
            self.voices[name] = v
        return self.voices[name]

    def tokens(self, text: str, v: dict, rng) -> list[int] | None:
        """Speech tokens, 50 per second. None: the model did not come to an end."""
        target = self.tokenizer.encode(text)
        ids = [*v["prompt_text"], *target]
        emb = self.text.run(["text_emb"], {"text": np.array([ids], np.int64)})[0].reshape(-1, WIDTH)
        x = np.concatenate([self.marks[:1], np.array(v["llm_spk"], np.float32)[None], emb, self.marks[1:], self.speech[v["prompt_speech_token"]]])
        x, past, out = x.astype(np.float16)[None], [self.value(np.zeros((1, 16, 0, 64), np.float16))] * len(self.names), []
        wanted = ["logp", *(n.replace("past", "present") for n in self.names)]
        for i in range(len(target) * 30):
            logp, *past = self.lm.run_with_ort_values(wanted, {"xs": self.value(x), **dict(zip(self.names, past))})
            logp = logp.numpy().reshape(-1).astype(np.float64)
            if i < len(target) * 3:
                logp[END] = -np.inf
            best = np.argpartition(logp, -TOP_K)[-TOP_K:]
            p = np.exp(logp[best] - logp[best].max())
            token = int(rng.choice(best, p=p / p.sum()))
            if token == END:
                return out
            out.append(token)
            x = self.speech[token][None, None]
        return None

    def mel(self, tokens: list[int], v: dict, rng) -> np.ndarray:
        """(80, frames) of the new sound: flow matching with classifier-free guidance, conditioned on the voice."""
        start = v["prompt_frames"]
        total = start + len(tokens) * RATE // (50 * HOP)
        given = {"token": np.array([[*v["prompt_speech_token"], *tokens]], np.int64), "embedding": np.array([v["embedding"]], np.float32),
                 "frame_ref": np.zeros(total, np.float32)}
        mu, spks = self.encoder.run(["mu", "spks"], given)
        none = np.zeros((1, MEL, total), np.float32)
        cond = none.copy()
        cond[0, :, :start] = v["feat"]
        fixed = {"mask": np.ones((2, 1, total), np.float32), "mu": np.concatenate([mu.reshape(1, MEL, total), none]),
                 "spks": np.concatenate([spks.reshape(1, MEL), np.zeros((1, MEL), np.float32)]), "cond": np.concatenate([cond, none])}
        x = rng.standard_normal((1, MEL, total), np.float32)
        times = 1 - np.cos(np.linspace(0, 1, STEPS + 1) * np.pi / 2)
        for a, b in zip(times, times[1:]):
            d = self.estimator.run(["dphi"], {"x": np.concatenate([x, x]), "t": np.array([a, a], np.float32), **fixed})[0]
            x += np.float32(b - a) * ((1 + GUIDANCE) * d[:1] - GUIDANCE * d[1:])
        return x[0, :, start:]

    def part(self, text: str, v: dict, speed: float, seed: int) -> np.ndarray:
        for n in range(TRIES):
            rng = np.random.default_rng([seed, n])
            if tokens := self.tokens(text, v, rng):
                break
        else:
            raise ValueError(f"the model did not finish this text: {text[:40]}")
        mel = self.mel(tokens, v, rng)
        if speed != 1:
            at = np.linspace(0, mel.shape[1] - 1, max(2, round(mel.shape[1] / speed)))
            mel = np.stack([np.interp(at, np.arange(mel.shape[1]), row) for row in mel]).astype(np.float32)
        given = {"mel": mel[None], "phase": rng.uniform(-np.pi, np.pi, (1, 9, 1)).astype(np.float32), "noise": rng.standard_normal((1, 1, HOP * mel.shape[1]), np.float32)}
        return self.vocoder.run(["wav"], given)[0].reshape(-1)

    def speak(self, text: str, voice: str, speed: float) -> np.ndarray:
        v, out = self.voice(voice), []
        for p in parts(readable(text)):
            out += [self.part(p, v, speed, zlib.crc32(f"{voice}\0{p}".encode())), np.zeros(round(GAP_S * RATE / speed), np.float32)]
        if not out:
            raise ValueError("the text has nothing to say")
        return np.concatenate(out[:-1])


def main() -> None:
    model = Breezy(Path(sys.argv[1]))
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin.buffer:
        try:
            job = json.loads(line)
            x = model.speak(job["text"], job["voice"], job["speed"])
            if not np.isfinite(x).all() or np.abs(x).max() < 0.01:
                raise ValueError("the model returned no sound")
            with wave.open(job["out"], "wb") as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(RATE)
                f.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
            answer = {"seconds": round(len(x) / RATE, 3)}
        except Exception as e:
            answer = {"error": f"{type(e).__name__}: {e}"[:400]}
        print(json.dumps(answer), flush=True)


if __name__ == "__main__":
    main()
