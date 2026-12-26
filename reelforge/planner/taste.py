"""Brand & creator TasteProfile schema and safe YAML/JSON loader.

Defines reusable editorial guardrails (banned phrases, target cuts-per-minute,
caption keyword/speaker palette, default style/aspect, preferred camera grammar,
and voice id) with Quiet.NEW serialization and zero default_factory.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

import yaml
from pydantic import Field, model_validator

from reelforge.backends.base import Quiet
from reelforge.backends.threejs_fx import HEX
from reelforge.cinema import CameraTrajectory, ShotSize
from reelforge.styles import get_style

AspectName = Literal["9:16", "16:9", "1:1"]
VALID_SHOT_SIZES: frozenset[str] = frozenset(get_args(ShotSize))
VALID_TRAJECTORIES: frozenset[str] = frozenset(get_args(CameraTrajectory))

_HEX_RX = re.compile(HEX)
_VOICE_RX = re.compile(r"^[^\s-]\S*$")
_RAW_SECRET_RX = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{6,}"
    r"|(?:gh[opsur]_|github_pat_)[A-Za-z0-9_]{4,}"
    r"|AIza[A-Za-z0-9_-]{4,}"
    r"|ya29\.[A-Za-z0-9_-]{6,}"
    r"|hf_[A-Za-z0-9]{12,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{12,}"
    r"|xox[abprs]-[A-Za-z0-9-]{6,}"
    r"|rpa_[A-Za-z0-9]{12,}"
    r"|a[ks]-[A-Za-z0-9]{12,}"
    r"|r8_[A-Za-z0-9]{12,}"
    r")"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|(?i:\bauthorization['\"]?\s*[:=]\s*['\"]?bearer\s+[A-Za-z0-9._-]{8,})",
)


def _clean_tuple(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        s = val.strip()
        return (s,) if s else ()
    if isinstance(val, (list, tuple, set)):
        out: list[str] = []
        seen: set[str] = set()
        for item in val:
            if not isinstance(item, str):
                raise ValueError(f"expected string item in sequence, got {type(item).__name__}")
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                out.append(cleaned)
        return tuple(out)
    raise ValueError(f"expected list or tuple of strings, got {type(val).__name__}")


class TasteProfile(Quiet):
    """Reusable creator/brand taste rules serialized quietly with zero default_factory."""

    name: str = "default"
    banned_phrases: tuple[str, ...] = ()
    target_cpm: float = Field(default=18.0, gt=0.0, le=120.0, allow_inf_nan=False)
    keyword_color: str | None = Field(default=None, pattern=HEX)
    keywords: tuple[str, ...] = ()
    speaker_colors: dict[str, str] | None = None
    default_style: str = ""
    default_aspect: AspectName = "9:16"
    preferred_shot_size: str = ""
    preferred_trajectory: str = ""
    voice_id: str = ""
    NEW: ClassVar[frozenset[str]] = frozenset({
        "name",
        "banned_phrases",
        "target_cpm",
        "keyword_color",
        "keywords",
        "speaker_colors",
        "default_style",
        "default_aspect",
        "preferred_shot_size",
        "preferred_trajectory",
        "voice_id",
    })

    @model_validator(mode="before")
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "name" in out and isinstance(out["name"], str):
            out["name"] = out["name"].strip() or "default"
        if "banned_phrases" in out:
            out["banned_phrases"] = _clean_tuple(out["banned_phrases"])
        if "keywords" in out:
            out["keywords"] = _clean_tuple(out["keywords"])
        if "keyword_color" in out:
            kc = out["keyword_color"]
            if kc is None or (isinstance(kc, str) and not kc.strip()):
                out["keyword_color"] = None
            elif isinstance(kc, str):
                kc_clean = kc.strip()
                if not _HEX_RX.match(kc_clean):
                    raise ValueError(f"keyword_color {kc!r} is not a #RRGGBB hex color")
                out["keyword_color"] = kc_clean
        if "speaker_colors" in out:
            sc = out["speaker_colors"]
            if sc is None or (isinstance(sc, dict) and len(sc) == 0):
                out["speaker_colors"] = None
            elif isinstance(sc, dict):
                cleaned: dict[str, str] = {}
                for spk, col in sc.items():
                    if not isinstance(spk, str) or not spk.strip():
                        raise ValueError("speaker_colors keys must be non-empty strings")
                    if not isinstance(col, str) or not _HEX_RX.match(col.strip()):
                        raise ValueError(f"speaker_colors[{spk!r}] {col!r} is not a #RRGGBB hex color")
                    cleaned[spk.strip()] = col.strip()
                out["speaker_colors"] = cleaned or None
        for key in ("default_style", "preferred_shot_size", "preferred_trajectory", "voice_id"):
            if key in out and isinstance(out[key], str):
                out[key] = out[key].strip()
            elif key in out and out[key] is None:
                out[key] = ""
        return out

    @model_validator(mode="after")
    def _validate_refs(self) -> TasteProfile:
        if self.default_style:
            get_style(self.default_style)
        if self.preferred_shot_size and self.preferred_shot_size not in VALID_SHOT_SIZES:
            choices = ", ".join(sorted(VALID_SHOT_SIZES))
            raise ValueError(f"unknown preferred_shot_size {self.preferred_shot_size!r}; choose {choices}")
        if self.preferred_trajectory and self.preferred_trajectory not in VALID_TRAJECTORIES:
            choices = ", ".join(sorted(VALID_TRAJECTORIES))
            raise ValueError(f"unknown preferred_trajectory {self.preferred_trajectory!r}; choose {choices}")
        if self.voice_id and not _VOICE_RX.match(self.voice_id):
            raise ValueError(f"invalid voice_id {self.voice_id!r}; must not contain spaces or start with '-'")
        return self


def _reject_secrets(raw: str, source_name: str) -> None:
    if _RAW_SECRET_RX.search(raw):
        raise ValueError(
            f"taste profile {source_name} contains a raw secret/token prefix; "
            "remove credentials before loading"
        )


def load_taste(path: Path | str) -> TasteProfile:
    """Load a TasteProfile from a YAML or JSON file via yaml.safe_load, rejecting raw secrets."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"taste profile not found: {p}")
    raw = p.read_text(encoding="utf-8")
    _reject_secrets(raw, p.name)
    parsed = yaml.safe_load(raw)
    if parsed is None:
        return TasteProfile()
    if not isinstance(parsed, dict):
        raise ValueError(f"taste profile {p.name} must be a YAML/JSON mapping, got {type(parsed).__name__}")
    return TasteProfile.model_validate(parsed)


def strip_banned_phrases(text: str, taste: TasteProfile | None) -> str:
    """Remove any taste.banned_phrases occurrences from text and clean leftover punctuation/spacing."""
    if not text or taste is None or not taste.banned_phrases:
        return text
    out = text
    for phrase in sorted(taste.banned_phrases, key=len, reverse=True):
        if not phrase:
            continue
        norm_p = unicodedata.normalize("NFKC", phrase).strip()
        if not norm_p:
            continue
        flags = re.IGNORECASE if norm_p.isascii() else 0
        out = re.sub(re.escape(norm_p), "", out, flags=flags)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"^[\s,:;，、：；\-]+", "", out)
    return out.strip()
