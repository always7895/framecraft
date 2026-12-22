"""Build the release archives from the committed tree: dist/framecraft-v<version>.zip, .tar.gz and SHA256SUMS.txt.

  python tools/build_release.py

git archive packs tracked files only, so caches, local settings and untracked files cannot get in. Each archive is read back and
compared with the commit, file by file.
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
import tomllib
from pathlib import Path

from privacy_scan import members, scan_repo

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), "-c", "core.quotepath=false", *args], check=True, capture_output=True).stdout


def main() -> int:
    if git("status", "--porcelain"):
        print("commit or remove local changes first")
        return 1
    name = f"framecraft-v{tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']['version']}"
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    want = {f"{name}/{p}" for p in git("ls-tree", "-r", "-z", "--name-only", "HEAD").decode().split("\0") if p}
    sums = []
    for fmt in ("zip", "tar.gz"):
        out = dist / f"{name}.{fmt}"
        git("archive", f"--format={fmt}", f"--prefix={name}/", f"--output={out}", "HEAD")
        got = {n: raw for n, raw, _ in members(out)}
        if bad := (got.keys() ^ want) or {n for n, raw in got.items() if raw != (ROOT / n.removeprefix(f"{name}/")).read_bytes()}:
            print(f"{out.name} differs from the commit: {sorted(bad)[:5]}")
            return 1
        sums.append(f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}\n")
    (dist / "SHA256SUMS.txt").write_text("".join(sums), encoding="utf-8", newline="\n")
    n, found = scan_repo(ROOT)
    print("".join(sums) + "\n".join([*found, f"{len(found)} findings in {n} files"]))
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
