"""Check a film for six platforms or Postiz, build an upload package, and send it only when you say so.

  framecraft publish --video FILM.mp4 --platforms youtube_shorts,tiktok --meta META.json                    dry run (default)
  framecraft publish --video FILM.mp4 --platforms youtube_shorts,tiktok --meta META.json --approve-publish  send

Tokens come from environment variables only. Without a token the package is still built and nothing is sent. A film of autopilot has a
provenance.json next to it, which is read by itself. For any other film give --provenance FILE or --confirm-rights.
Exit code 2: a platform is still processing the film. Run the same command again to ask; it is not sent twice.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from framecraft import plugins
from framecraft.schema.provenance import Provenance

from .base import Meta
from .package import publish_all
from .platforms import all_platforms


def main(argv=None) -> int:
    plugins.load()
    ap = argparse.ArgumentParser(prog="framecraft publish", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True, help="JSON: title, description, tags, language, privacy ...")
    ap.add_argument("--platforms", default="all", help="all (without postiz/longform), or a comma list of " + ", ".join(all_platforms()))
    ap.add_argument("--out", type=Path, default=Path("out/publish"))
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--dry-run", action="store_true", help="the default: check and package, send nothing")
    how.add_argument("--approve-publish", action="store_true", help="send to every platform whose token is set")
    ap.add_argument("--provenance", type=Path, help="default: provenance.json next to the film")
    ap.add_argument("--confirm-rights", action="store_true", help="you state that you may publish everything in this film; only for a film without provenance.json")
    ap.add_argument("--force-republish", action="store_true", help="send again although a receipt says this film was sent")
    a = ap.parse_args(argv)
    record = a.provenance or a.video.parent / "provenance.json"
    try:
        provenance = Provenance.model_validate_json(record.read_bytes()) if a.provenance or record.is_file() else None
        rows = publish_all(a.video, Meta.model_validate_json(a.meta.read_bytes()), a.out, a.platforms, approve_publish=a.approve_publish, provenance=provenance,
                           rights_confirmed=a.confirm_rights, force_republish=a.force_republish)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps([r.model_dump() for r in rows], ensure_ascii=False, indent=1))
    states = {r.status for r in rows}
    return 1 if states & {"blocked", "failed", "unknown"} else 2 if "processing" in states else 0


if __name__ == "__main__":
    sys.exit(main())
