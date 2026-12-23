"""The manuals for AI agents that come with FrameCraft.

  framecraft skills install --dest DIR     copy them to DIR/<skill>/SKILL.md

You name the folder; there is no default, and settings folders of your agent are not looked for. A file that exists is never overwritten.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SKILLS = Path(__file__).with_name("_skills")


def install(dest: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {"installed": [], "skipped": []}
    for source in sorted(p for p in SKILLS.rglob("*") if p.is_file()):
        name = source.relative_to(SKILLS)
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(dest / name, "xb") as f:  # x: the check and the creation are one step, and a link is not followed
                f.write(source.read_bytes())
        except FileExistsError:
            out["skipped"].append(name.as_posix())
        else:
            out["installed"].append(name.as_posix())
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft skills", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND").add_parser("install")
    p.add_argument("--dest", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        r = install(a.dest)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
