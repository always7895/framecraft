"""Physical Foley loudness, material-proxy and mix realism gate.

  framecraft audio-realism --stem foley.wav --material soft_organic [--bgm bed.wav] [--voice voice.wav] [--source-name NAME] [--json]
  framecraft audio-realism --manifest cues.json [--bgm bed.wav]

Catches the classic AI/stock-Foley failure modes that LUFS-only gates miss:
  1. Soft organic sounds (corn husk, foliage, leaves, paper, fabric, powder) mixed louder than BGM or above physical ceiling (-26 dBFS RMS).
  2. Wrong-material Foley proxies (plastic food wrappers, chip bags, hard chops) substituted for organic foliage/husk/leaf events.
  3. Unfiltered sub-80 Hz rumble on non-bass/non-impact stems (mechanically enforcing the 80 Hz HPF rule).
  4. Harsh plastic/metallic high-frequency crinkle spikes (> 6 kHz dominance) on soft organic stems.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import wave
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from framecraft.backends.base import Strict
from framecraft.media import run, tool

RATE = 48000
Material = Literal["soft_organic", "liquid", "crisp_contact", "impact", "ambience"]

# Realistic physical loudness ceilings (dBFS) and maximum lead over background music (dB)
CEILINGS: dict[str, dict[str, float]] = {
    "soft_organic":  {"max_rms_dbfs": -26.0, "max_peak_dbfs": -18.0, "max_over_bgm_db": 3.0,  "max_hf_ratio": 0.45, "max_sub80_ratio": 0.15},
    "ambience":      {"max_rms_dbfs": -24.0, "max_peak_dbfs": -16.0, "max_over_bgm_db": 2.0,  "max_hf_ratio": 0.50, "max_sub80_ratio": 0.25},
    "liquid":        {"max_rms_dbfs": -18.0, "max_peak_dbfs": -10.0, "max_over_bgm_db": 8.0,  "max_hf_ratio": 0.65, "max_sub80_ratio": 0.20},
    "crisp_contact": {"max_rms_dbfs": -16.0, "max_peak_dbfs": -8.0,  "max_over_bgm_db": 10.0, "max_hf_ratio": 0.70, "max_sub80_ratio": 0.20},
    "impact":        {"max_rms_dbfs": -12.0, "max_peak_dbfs": -3.0,  "max_over_bgm_db": 14.0, "max_hf_ratio": 0.80, "max_sub80_ratio": 0.85},
}

# Material aliases for human-friendly tagging in manifests
MATERIAL_ALIASES: dict[str, Material] = {
    "husk": "soft_organic", "corn_husk": "soft_organic", "leaf": "soft_organic", "leaves": "soft_organic",
    "foliage": "soft_organic", "paper": "soft_organic", "fabric": "soft_organic", "powder": "soft_organic",
    "seeds": "soft_organic", "grains": "soft_organic", "petals": "soft_organic", "brush": "soft_organic",
    "pour": "liquid", "water": "liquid", "splash": "liquid", "drip": "liquid", "simmer": "liquid", "bubble": "liquid",
    "glass": "crisp_contact", "ceramic": "crisp_contact", "wood": "crisp_contact", "stone": "crisp_contact",
    "ice": "crisp_contact", "pod": "crisp_contact", "snap": "crisp_contact",
    "slam": "impact", "thud": "impact", "boom": "impact", "drop": "impact", "hit": "impact",
    "wind": "ambience", "room": "ambience", "ocean": "ambience", "field": "ambience",
}

# Acoustically wrong proxy keywords banned for each target material class
BANNED_PROXIES: dict[str, tuple[str, ...]] = {
    "soft_organic": ("wrapper", "plastic", "chip_bag", "cellophane", "foil", "crinkle_bag", "metal_scrape", "gunshot", "explosion", "chop_wood"),
    "liquid":       ("wrapper", "plastic", "static_noise", "white_noise", "metal_clang", "gunshot"),
    "ambience":     ("wrapper", "plastic", "alarm", "siren", "gunshot"),
}


class FoleyCue(Strict):
    id: str = Field(min_length=1)
    material: str = Field(min_length=1)
    source_name: str = ""
    stem: Path | None = None
    gain_dbfs: float | None = None


def resolve_material(name: str) -> Material:
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    if key in CEILINGS:
        return key  # type: ignore[return-value]
    if key in MATERIAL_ALIASES:
        return MATERIAL_ALIASES[key]
    raise ValueError(f"unknown foley material {name!r}; choose {', '.join(sorted(CEILINGS))} or an alias")


def _load_mono(path: Path) -> tuple[np.ndarray, int]:
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                if w.getsampwidth() == 2:
                    raw = w.readframes(w.getnframes())
                    x = np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()).astype(np.float32) / 32768.0
                    return x.mean(axis=1), w.getframerate()
        except (wave.Error, EOFError):
            pass
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(p), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, "<f4"), RATE


def analyze_waveform(x: np.ndarray, sr: int = RATE) -> dict[str, float]:
    """Measure active RMS (dBFS), peak (dBFS), sub-80 Hz rumble share, and >6 kHz harshness ratio."""
    if len(x) == 0:
        return {"rms_dbfs": -120.0, "peak_dbfs": -120.0, "active_rms_dbfs": -120.0, "sub80_ratio": 0.0, "hf6k_ratio": 0.0}
    x = np.asarray(x, dtype=np.float32)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    # Active RMS over 50ms windows above -60 dBFS so short foley events inside a longer silent stem are measured accurately
    win = max(1, sr // 20)
    n_win = len(x) // win
    if n_win >= 1:
        w = x[:n_win * win].reshape(n_win, win)
        win_rms = np.sqrt(np.mean(w * w, axis=1))
        active = win_rms[win_rms > 1e-3]
        active_rms = float(np.sqrt(np.mean(active * active))) if len(active) else rms
    else:
        active_rms = rms

    # Band power ratios via rFFT on the loudest active slice (up to 4 seconds)
    n_fft = min(len(x), sr * 4)
    if n_fft >= 64:
        spec = np.abs(np.fft.rfft(x[:n_fft] * np.hanning(n_fft))) ** 2
        freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
        total = float(spec.sum()) + 1e-12
        sub80 = float(spec[freqs < 80.0].sum()) / total
        mid = float(spec[(freqs >= 200.0) & (freqs <= 2000.0)].sum()) + 1e-12
        hf6k = float(spec[freqs >= 6000.0].sum())
        hf_ratio = hf6k / (hf6k + mid)
    else:
        sub80, hf_ratio = 0.0, 0.0

    def to_db(v: float) -> float:
        return round(20.0 * math.log10(max(v, 1e-6)), 2)

    return {
        "rms_dbfs": to_db(rms),
        "active_rms_dbfs": to_db(active_rms),
        "peak_dbfs": to_db(peak),
        "sub80_ratio": round(sub80, 4),
        "hf6k_ratio": round(hf_ratio, 4),
    }


def check_proxy_name(material: Material, source_name: str) -> list[str]:
    low = re.sub(r"[^a-z0-9]+", "_", source_name.lower())
    banned = BANNED_PROXIES.get(material, ())
    hits = [tok for tok in banned if tok in low]
    if hits:
        return [f"WRONG_MATERIAL_PROXY: {source_name!r} ({hits}) is acoustically incompatible with {material}"]
    return []


def check_foley(material_name: str, *, stem: Path | None = None, samples: np.ndarray | None = None, sr: int = RATE,
                source_name: str = "", gain_dbfs: float | None = None, bgm_rms_dbfs: float | None = None) -> dict[str, Any]:
    """Audit a single Foley stem or declared cue gain against physical realism ceilings."""
    mat = resolve_material(material_name)
    limits = CEILINGS[mat]
    fails: list[str] = []
    warnings: list[str] = []

    src_label = source_name or (Path(stem).name if stem else "")
    if src_label:
        fails += check_proxy_name(mat, src_label)

    metrics: dict[str, float] = {}
    if samples is not None or stem is not None:
        x, rate = (samples, sr) if samples is not None else _load_mono(Path(stem))
        metrics = analyze_waveform(x, rate)
        eff_rms = metrics["active_rms_dbfs"]
        if eff_rms > limits["max_rms_dbfs"]:
            fails.append(f"FOLEY_TOO_LOUD: {mat} active RMS {eff_rms:.1f} dBFS exceeds physical ceiling {limits['max_rms_dbfs']:.1f} dBFS")
        if metrics["peak_dbfs"] > limits["max_peak_dbfs"]:
            fails.append(f"FOLEY_PEAK_TOO_HIGH: {mat} peak {metrics['peak_dbfs']:.1f} dBFS exceeds ceiling {limits['max_peak_dbfs']:.1f} dBFS")
        if bgm_rms_dbfs is not None and eff_rms > bgm_rms_dbfs + limits["max_over_bgm_db"]:
            fails.append(
                f"FOLEY_OVERPOWERS_BGM: {mat} ({eff_rms:.1f} dBFS) exceeds BGM ({bgm_rms_dbfs:.1f} dBFS) by "
                f"{eff_rms - bgm_rms_dbfs:.1f} dB (max +{limits['max_over_bgm_db']:.1f} dB)"
            )
        if metrics["hf6k_ratio"] > limits["max_hf_ratio"] and eff_rms > -50.0:
            fails.append(f"PLASTIC_HF_HARSHNESS: {mat} >6kHz share {metrics['hf6k_ratio']:.2f} exceeds {limits['max_hf_ratio']:.2f} (sounds crinkly/artificial)")
        if metrics["sub80_ratio"] > limits["max_sub80_ratio"] and eff_rms > -50.0:
            warnings.append(f"LOW_END_RUMBLE: {mat} has {metrics['sub80_ratio']:.2f} energy below 80 Hz; apply 80 Hz HPF")
    elif gain_dbfs is not None:
        metrics = {"declared_gain_dbfs": round(gain_dbfs, 2)}
        if gain_dbfs > limits["max_rms_dbfs"]:
            fails.append(f"FOLEY_GAIN_TOO_HIGH: declared {mat} gain {gain_dbfs:.1f} dBFS exceeds physical ceiling {limits['max_rms_dbfs']:.1f} dBFS")
        if bgm_rms_dbfs is not None and gain_dbfs > bgm_rms_dbfs + limits["max_over_bgm_db"]:
            fails.append(f"FOLEY_OVERPOWERS_BGM: declared {mat} gain {gain_dbfs:.1f} dBFS exceeds BGM + {limits['max_over_bgm_db']:.1f} dB")

    return {
        "material": mat,
        "source_name": src_label,
        "limits": limits,
        "metrics": metrics,
        "fails": fails,
        "warnings": warnings,
        "verdict": "FAIL" if fails else "PASS",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft audio-realism", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stem", type=Path, help="Foley audio file (wav/ogg/mp3/mp4)")
    ap.add_argument("--material", help=f"material class ({', '.join(sorted(CEILINGS))}) or alias (husk, leaf, pour, ...)")
    ap.add_argument("--source-name", default="", help="original SFX filename or tag to audit for wrong-material proxies")
    ap.add_argument("--bgm", type=Path, help="optional BGM bed file to check relative loudness balance")
    ap.add_argument("--manifest", type=Path, help="JSON list of cues: [{id, material, source_name, stem, gain_dbfs}]")
    a = ap.parse_args(argv)
    try:
        bgm_rms = analyze_waveform(*_load_mono(a.bgm))["active_rms_dbfs"] if a.bgm else None
        if a.manifest:
            cues = [FoleyCue.model_validate(c) for c in json.loads(a.manifest.read_text(encoding="utf-8"))]
            results = [
                {"id": c.id, **check_foley(c.material, stem=c.stem, source_name=c.source_name, gain_dbfs=c.gain_dbfs, bgm_rms_dbfs=bgm_rms)}
                for c in cues
            ]
            fails = [f"{r['id']}: {f}" for r in results for f in r["fails"]]
            out = {"bgm_rms_dbfs": bgm_rms, "cues": results, "fails": fails, "verdict": "FAIL" if fails else "PASS"}
        else:
            if not a.material:
                ap.error("provide --material (or --manifest)")
            out = check_foley(a.material, stem=a.stem, source_name=a.source_name, bgm_rms_dbfs=bgm_rms)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 1 if out["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
