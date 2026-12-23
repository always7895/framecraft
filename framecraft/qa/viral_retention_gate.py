"""Deprecated name of framecraft.qa.structure_gate, kept for one version. The gate measures structure, not retention."""
from __future__ import annotations

import sys
import warnings

from . import structure_gate
from .structure_gate import *  # noqa: F403

RetentionPolicy = structure_gate.StructurePolicy
NOTICE = 'the "retention" command and framecraft.qa.viral_retention_gate are deprecated; use "framecraft structure" and framecraft.qa.structure_gate'
warnings.warn(NOTICE, DeprecationWarning, stacklevel=2)


def main(argv=None) -> int:
    print(f"warning: {NOTICE}", file=sys.stderr)
    return structure_gate.main(argv)


if __name__ == "__main__":
    sys.exit(main())
