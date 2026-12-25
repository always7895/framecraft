"""Zero-dependency deterministic shrinking property-based testing helper.

Runs natively in pytest on Ubuntu and Windows with zero extra runtime/test dependencies.
On any failure, automatically delta-shrinks the counterexample and reports the seed + minimal failing input.
"""
from __future__ import annotations

import random
from collections.abc import Callable
from typing import Any


def _shrink_value(v: Any) -> list[Any]:
    out: list[Any] = []
    if isinstance(v, bool):
        return [False] if v else []
    if isinstance(v, int):
        if v != 0:
            out.append(0)
            if abs(v) > 1:
                out.append(v // 2)
                out.append(v - 1 if v > 0 else v + 1)
    elif isinstance(v, float):
        if v != 0.0:
            out.append(0.0)
            out.append(round(v / 2.0, 4))
    elif isinstance(v, str):
        if len(v) > 1:
            out.append(v[: len(v) // 2])
            out.append(v[1:])
            out.append(v[:-1])
        elif len(v) == 1:
            out.append("")
    elif isinstance(v, list):
        if len(v) > 1:
            out.append(v[: len(v) // 2])
            out.append(v[len(v) // 2 :])
            out.append(v[:-1])
            out.append(v[1:])
        for i, item in enumerate(v):
            for s in _shrink_value(item)[:2]:
                out.append([*v[:i], s, *v[i + 1 :]])
    elif isinstance(v, tuple):
        for i, item in enumerate(v):
            for s in _shrink_value(item)[:2]:
                out.append((*v[:i], s, *v[i + 1 :]))
    elif isinstance(v, dict):
        keys = list(v)
        if len(keys) > 1:
            out.append({k: v[k] for k in keys[:-1]})
        for k in keys:
            for s in _shrink_value(v[k])[:2]:
                out.append({**v, k: s})
    return out


def forall(
    gen: Callable[[random.Random], Any],
    prop: Callable[[Any], None],
    *,
    trials: int = 120,
    seed: int = 20261225,
    max_shrinks: int = 60,
) -> None:
    """Run `prop(gen(rng))` for `trials` deterministic draws; shrink any counterexample."""
    rng = random.Random(seed)
    for idx in range(trials):
        sample = gen(rng)
        try:
            prop(sample)
        except Exception as first_err:
            best = sample
            best_err = first_err
            for _ in range(max_shrinks):
                improved = False
                for cand in _shrink_value(best):
                    try:
                        prop(cand)
                    except Exception as e:
                        best, best_err = cand, e
                        improved = True
                        break
                if not improved:
                    break
            raise AssertionError(
                f"Property failed on trial {idx} (seed={seed}). "
                f"Shrunk counterexample: {best!r} -> {type(best_err).__name__}: {best_err}"
            ) from best_err
