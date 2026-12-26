"""Mechanically enforced prose hygiene tests (Part 2: rules converted from prose into CI tests)."""
from __future__ import annotations

from pathlib import Path

from reelforge.qa.enforced_rules import lint_docs_and_skills

ROOT = Path(__file__).resolve().parents[1]


def test_skills_and_security_prose_hygiene():
    res = lint_docs_and_skills(ROOT, max_skill_bytes=4800)
    assert res["verdict"] == "PASS", res
    assert res["total_skill_bytes"] <= 4800
    assert len(res["skill_bytes"]) == 3
