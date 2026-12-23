"""Check a film for six platforms, build an upload package, and send it only when you say so.

  framecraft publish --video FILM.mp4 --platforms youtube_shorts,tiktok --meta META.json                    dry run (default)
  framecraft publish --video FILM.mp4 --platforms youtube_shorts,tiktok --meta META.json --approve-publish  send

Tokens come from environment variables only. Without a token the package is still built and nothing is sent.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .base import Meta
from .package import publish_all
from .platforms import PLATFORMS


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="framecraft publish", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True, help="JSON: title, description, tags, language, privacy ...")
    ap.add_argument("--platforms", default="all", help="all, or a comma list of " + ", ".join(PLATFORMS))
    ap.add_argument("--out", type=Path, default=Path("out/publish"))
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--dry-run", action="store_true", help="the default: check and package, send nothing")
    how.add_argument("--approve-publish", action="store_true", help="send to every platform whose token is set")
    a = ap.parse_args(argv)
    try:
        rows = publish_all(a.video, Meta.model_validate_json(a.meta.read_bytes()), a.out, a.platforms, approve_publish=a.approve_publish)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps([r.model_dump() for r in rows], ensure_ascii=False, indent=1))
    return 1 if any(r.status in ("blocked", "failed", "unknown") for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
