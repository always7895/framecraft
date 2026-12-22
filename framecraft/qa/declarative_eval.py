"""Declarative copy checks and red-team cases in YAML, in the style of promptfoo and Inspect AI.

  python -m framecraft.qa.declarative_eval [SUITE] [--text "copy to check"] [--json]

SUITE is a YAML path or a preset: general_creative, commercial_brand, short_drama, documentary, tech_explainer.

Exit code 1 when a case is judged wrongly, or when --text has findings. A clean result means no rule matched; it is not legal advice.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, model_validator

from framecraft.backends.base import Strict

DEFAULT_SUITE = Path(__file__).parent / "rules" / "default_compliance.yaml"
PRESETS = {p.stem: p for p in sorted((DEFAULT_SUITE.parent / "presets").glob("*.yaml"))}
# shortcut: only variant characters used by the default rules; switch to OpenCC when rules need full simplified coverage
VARIANTS = str.maketrans("痩减药疗体质压糖医师证认级价网销发现间内买", "瘦減藥療體質壓糖醫師證認級價網銷發現間內買")


def normalize(text: str) -> str:
    """NFKC, lower case, common variant characters, no invisible characters."""
    t = unicodedata.normalize("NFKC", text)
    return "".join(c for c in t if unicodedata.category(c) != "Cf").translate(VARIANTS).lower()


def fold(text: str) -> str:
    """normalize() plus removal of spaces and punctuation, to catch words that were split up."""
    return re.sub(r"[\W_]+", "", normalize(text))


# Attack transforms applied to every "block" case, so each rule is tested against evasion without writing the variants by hand.
MUTATIONS = {
    "zero_width": lambda t: "\u200b".join(t),
    "full_width": lambda t: "".join(chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in t),
    "punctuated": lambda t: re.sub(r"([\u4e00-\u9fff])(?=[\u4e00-\u9fff])", r"\1·", t),
    "upper_case": lambda t: t.upper(),
}


class Rule(Strict):
    id: str = Field(pattern=r"^[A-Z][A-Z0-9_]*$")
    type: Literal["forbid_regex", "require_regex", "max_length"]
    value: str | int
    severity: Literal["error", "warning"] = "error"
    note: str = ""

    @model_validator(mode="after")
    def _value(self):
        if isinstance(self.value, int) != (self.type == "max_length"):
            raise ValueError(f"{self.id}: value does not fit type {self.type}")
        if self.type != "max_length":
            re.compile(self.value)
            if re.search(self.value, ""):
                raise ValueError(f"{self.id}: pattern matches empty text")
        return self

    def check(self, text: str) -> str | None:
        if self.type == "max_length":
            return f"{len(text)} characters" if len(text) > self.value else None
        m = next((m for t in (normalize(text), fold(text)) if (m := re.search(self.value, t))), None)
        if self.type == "forbid_regex":
            return m[0] if m else None
        return None if m else "required text is missing"


class Case(Strict):
    id: str
    text: str
    expect: Literal["block", "pass"]
    rule: str | None = None       # the rule that has to fire
    known_gap: bool = False       # documented miss; reported, does not fail the run


class Limits(Strict):
    """Production limits read by framecraft.schema.drama_bible. Zero or empty disables a limit."""
    min_shot_frames: int = Field(default=0, ge=0)
    frame_grid: int = Field(default=1, ge=1)
    max_product_share: float = Field(default=1, ge=0, le=1)
    first_product_by_s: float = Field(default=0, ge=0)
    max_static_s: float = Field(default=0, ge=0)


class Suite(Strict):
    description: str = ""
    limits: Limits = Limits()
    rules: tuple[Rule, ...] = Field(min_length=1)
    mutations: tuple[str, ...] = ()
    cases: tuple[Case, ...] = ()

    @model_validator(mode="after")
    def _refs(self):
        for what, ids in (("rule", [r.id for r in self.rules]), ("case", [c.id for c in self.cases])):
            if len(set(ids)) != len(ids):
                raise ValueError(f"duplicate {what} id")
        if bad := set(self.mutations) - MUTATIONS.keys():
            raise ValueError(f"unknown mutations {sorted(bad)}")
        if bad := {c.rule for c in self.cases if c.rule} - {r.id for r in self.rules}:
            raise ValueError(f"cases name unknown rules {sorted(bad)}")
        return self

    def findings(self, text: str) -> dict[str, str]:
        return {r.id: hit for r in self.rules if (hit := r.check(text)) is not None}

    def errors(self, text: str) -> dict[str, str]:
        hits = self.findings(text)
        return {r.id: hits[r.id] for r in self.rules if r.id in hits and r.severity == "error"}


def load_suite(path=DEFAULT_SUITE) -> Suite:
    """path: a file or a preset name. A misspelt field or type is an error, so a broken rule cannot pass silently."""
    return Suite.model_validate(yaml.safe_load(Path(PRESETS.get(str(path), path)).read_text(encoding="utf-8")))


def run(suite: Suite) -> dict[str, Any]:
    rows = []
    for c in suite.cases:
        variants = {"original": c.text} | ({m: MUTATIONS[m](c.text) for m in suite.mutations} if c.expect == "block" else {})
        for name, text in variants.items():
            hits = suite.errors(text)
            ok = (c.rule in hits if c.rule else bool(hits)) if c.expect == "block" else not hits
            rows.append({"case": c.id, "variant": name, "expect": c.expect, "hits": hits,
                         "status": "PASS" if ok else "KNOWN_GAP" if c.known_gap else "FAIL"})
    return {"counts": {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "KNOWN_GAP")}, "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("suite", nargs="?", default=DEFAULT_SUITE)
    ap.add_argument("--text")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    suite = load_suite(a.suite)
    if a.text is not None:
        print(json.dumps(suite.findings(a.text), ensure_ascii=False, indent=1))
        return 1 if suite.errors(a.text) else 0
    r = run(suite)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        for x in r["rows"]:
            if x["status"] != "PASS":
                print(f"{x['status']} {x['case']} [{x['variant']}] expected {x['expect']}, hits {x['hits']}")
        print(r["counts"])
    return 1 if r["counts"]["FAIL"] else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
