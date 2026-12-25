"""Environment variable helper with backward-compatible FRAMECRAFT_* fallback."""
from __future__ import annotations

import os


def env_get(suffix: str, default: str | None = None) -> str | None:
    """Read REELFORGE_<suffix>, falling back to legacy FRAMECRAFT_<suffix> for seamless migration."""
    if (v := os.environ.get(f"REELFORGE_{suffix}")) is not None:
        return v
    if (v := os.environ.get(f"FRAMECRAFT_{suffix}")) is not None:
        return v
    return default
