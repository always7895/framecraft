"""Fail when the repository holds secrets, personal paths, private endpoints or your own blocked names.

  python tools/privacy_scan.py [ROOT]      scan files, file names, git history and release archives in dist/; exit 1 on any finding

Patterns below are generic. Names of clients or people do not belong in a public file, not even as hashes: put them in
.privacy_terms.local (one per line, git-ignored) or pass --terms FILE. Findings never print the matched text in full.
"""
from __future__ import annotations

import argparse
import io
import re
import subprocess
import sys
import tarfile
import unicodedata
import zipfile
from collections.abc import Iterator
from pathlib import Path

LOCAL_TERMS = ".privacy_terms.local"
JUNK = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".cache", ".tmp"}  # skipped outside git, forbidden in archives

_L = r"(?<![A-Za-z0-9])"
PATTERNS = {name: re.compile(rx) for name, rx in {
    "github-token": _L + r"(?:gh[opsur]_|github_pat_)[A-Za-z0-9_]{4,}",
    "openai-style-key": _L + r"sk-[A-Za-z0-9_-]{8,}",
    "google-api-key": _L + r"AIza[A-Za-z0-9_-]{4,}",
    "google-oauth-token": _L + r"ya29\.[A-Za-z0-9_-]{8,}",
    "huggingface-token": _L + r"hf_[A-Za-z0-9]{16,}",
    "aws-key": _L + r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    "slack-token": _L + r"xox[abprs]-[A-Za-z0-9-]{8,}",
    "runpod-key": _L + r"rpa_[A-Za-z0-9]{16,}",
    "modal-key": _L + r"a[ks]-[A-Za-z0-9]{16,}",
    "replicate-token": _L + r"r8_[A-Za-z0-9]{16,}",
    "fal-key": (
        r"(?i)(?:FAL_KEY['\"]?\s*[:=]\s*['\"]?|Authorization['\"]?\s*[:=]\s*['\"]?Key\s+)"
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:[0-9a-f]{16,}|"
        + _L + r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:[0-9a-f]{24,}"
    ),
    "webhook-url": (
        r"https?://(?:hooks\.slack\.com/services/[A-Za-z0-9/_-]+"
        r"|discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+"
        r"|qyapi\.weixin\.qq\.com/cgi-bin/webhook/send\?key=[A-Za-z0-9-]+"
        r"|open\.feishu\.cn/open-apis/bot/v2/hook/[A-Za-z0-9-]+"
        r"|oapi\.dingtalk\.com/robot/send\?access_token=[A-Za-z0-9]+)"
    ),
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "bearer-token": r"(?i)authorization['\"]?\s*[:=]\s*['\"]?bearer\s+[A-Za-z0-9._-]{12,}",
    "windows-user-path": r"(?i)(?<![a-z0-9])[a-z]:[\\/]+users[\\/]+[^\\/\s\"'<>|{}$%]+",
    "windows-project-path": r"(?i)(?<![a-z0-9])[a-z]:[\\/]+[a-z0-9]+_projects(?![a-z0-9])",
    "git-bash-path": r"(?i)(?<![\w.:/])/[a-z]/(?:users|[a-z0-9]+_projects)/",
    "unix-home-path": r"(?<![\w.:/])/(?:home|Users)/[A-Za-z0-9._-]+",
    "private-endpoint": r"(?i)[a-z0-9-]+\.(?:trycloudflare\.com|ngrok(?:-free)?\.(?:app|io|dev)|proxy\.runpod\.net|ts\.net)",
    "private-address": r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])",
    "email": r"(?<![\w.-])[A-Za-z0-9][\w.+-]*@(?!(?:[\w-]+\.)*(?:example\.(?:com|org|net)|[\w-]+\.invalid|invalid)\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w@])",
}.items()}


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def scan_text(text: str, terms: frozenset[str] = frozenset(), skip: tuple[str, ...] = ()) -> list[tuple[int, str, str]]:
    """[(line, rule, masked match)]. Also looks at the text with \\uXXXX escapes decoded, as JSON and notebooks write them."""
    versions = [text]
    if re.search(r"\\+u[0-9a-fA-F]{4}", text):
        versions.append(re.sub(r"\\+u([0-9a-fA-F]{4})", lambda m: chr(int(m[1], 16)), text).encode("utf-8", "replace").decode())
    out = set()
    for t in versions:
        for rule, rx in PATTERNS.items():
            if rule not in skip:
                out |= {(t.count("\n", 0, m.start()) + 1, rule, m[0][:4] + "***") for m in rx.finditer(t)}
        low = normalize(t)
        out |= {(low.count("\n", 0, low.index(w)) + 1, "blocked-name", "***") for w in terms if w in low}
    return sorted(out)


def scan_blob(name: str, raw: bytes, terms: frozenset[str]) -> list[str]:
    """Name and content of one file."""
    texts = [raw.decode("utf-8", "ignore")]
    if b"\0" in raw[:4096]:  # UTF-16 text and metadata inside binaries
        texts += [raw.decode("utf-16-le", "ignore"), raw.decode("utf-16-be", "ignore")]
    return [f"{name}: {rule} in file name" for _, rule, _ in scan_text(name, terms)] + \
        [f"{name}:{line}: {rule} {match}" for t in texts for line, rule, match in scan_text(t, terms)]


def git(root: Path, *args: str) -> str | None:
    p = subprocess.run(["git", "-C", str(root), "-c", "core.quotepath=false", *args], capture_output=True, stdin=subprocess.DEVNULL)
    return p.stdout.decode("utf-8", "replace") if p.returncode == 0 else None


def files(root: Path) -> list[Path]:
    """Tracked plus untracked files that git would add; every file when ROOT is not itself a git work tree."""
    if (root / ".git").exists():
        names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
        if names is None:
            raise RuntimeError("git ls-files failed; refusing to report a clean scan")
        return sorted({p for n in names.split("\0") if n and (p := root / n).is_file()})
    return sorted(p for p in root.rglob("*") if p.is_file() and not JUNK & set(p.relative_to(root).parts))


def members(archive: Path) -> Iterator[tuple[str, bytes, str]]:
    """(name, content, metadata) of every file and link in a .zip or tar archive, read in memory and never unpacked to disk."""
    raw = io.BytesIO(archive.read_bytes())
    if archive.suffix in (".zip", ".whl"):
        with zipfile.ZipFile(raw) as z:
            for i in z.infolist():
                if not i.is_dir():
                    yield i.filename, z.read(i), (i.comment + i.extra).decode("utf-8", "ignore")
    else:
        with tarfile.open(fileobj=raw) as t:
            for m in t:
                if not m.isdir():
                    yield m.name, t.extractfile(m).read() if m.isfile() else b"", f"{m.linkname} {m.uname} {m.gname}"


def scan_dist(root: Path, terms: frozenset[str]) -> tuple[int, list[str]]:
    """Release files are git-ignored, so the repository scan does not see them."""
    n, found = 0, []
    for p in sorted(x for x in (root / "dist").rglob("*") if x.is_file()):
        rel = p.relative_to(root).as_posix()
        if not p.name.endswith((".zip", ".tar.gz", ".tgz", ".whl")):
            n, found = n + 1, found + scan_blob(rel, p.read_bytes(), terms)
            continue
        found += [f"{rel}: {rule} in file name" for _, rule, _ in scan_text(rel, terms)]
        inside = list(members(p))
        if not inside:
            found.append(f"{rel}: empty archive")
        for name, raw, meta in inside:
            parts = set(Path(name).parts)
            if parts & (JUNK | {LOCAL_TERMS}) or any(x.startswith(".env") for x in parts):
                found.append(f"{rel}!{name}: file does not belong in a release")
            n, found = n + 1, found + scan_blob(f"{rel}!{name}", raw + b"\n" + meta.encode(), terms)
    return n, found


def scan_repo(root: Path, terms_file: Path | None = None) -> tuple[int, list[str]]:
    root = root.resolve()
    terms = frozenset(normalize(x.strip()) for f in (root / LOCAL_TERMS, terms_file) if f and (f == terms_file or f.is_file())
                      for x in f.read_text(encoding="utf-8").splitlines() if x.strip())
    checked = files(root)
    found = [x for p in checked for x in scan_blob(p.relative_to(root).as_posix(), p.read_bytes(), terms)]
    if (root / ".git").exists() and git(root, "rev-parse", "--verify", "-q", "HEAD"):
        # Deleted content is still published with the history. Commit e-mails are normal metadata, so only that rule is left out there.
        meta = git(root, "log", "--all", "--format=%h %an %ae %cn %ce %s %b")
        body = git(root, "log", "--all", "--format=commit %h", "-p", "--text", "--no-ext-diff", "--no-textconv")
        if meta is None or body is None:
            raise RuntimeError("git log failed; refusing to report a clean scan")
        found += [f"git metadata: {rule} {match}" for _, rule, match in scan_text(meta, terms, skip=("email",))]
        found += [f"git history: {rule} {match}" for rule, match in sorted({(r, m) for _, r, m in scan_text(body, terms)})]
    extra, more = scan_dist(root, terms) if (root / ".git").exists() else (0, [])
    return len(checked) + extra, sorted(set(found + more))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--terms", type=Path, help="extra blocked names, one per line, kept outside the repository")
    a = ap.parse_args(argv)
    n, found = scan_repo(a.root, a.terms)
    print("\n".join([*found, f"{len(found)} findings in {n} files"]))
    return 1 if found or not n else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
