"""Safe, idempotent harness registration (`reelforge harness setup`) for AI coding agents.

  reelforge harness setup --root ./out [--targets claude,codex,cursor,antigravity,pi] [--apply]

Security & safety guarantees:
  - Dry-run by default: nothing is modified unless `--apply` is passed explicitly.
  - Mandatory sandbox `--root`: hard-refuses filesystem roots, home directory, or parents of home.
  - Uses `sys.executable` with `-P` (`-m reelforge mcp --root <sandbox>`) so venv isolation works
    even from GUI harnesses and a hostile `json.py` inside the sandbox cannot hijack imports.
  - JSONC-safe: refuses to overwrite JSON files that contain comments/trailing commas; prints a
    clean copy-paste snippet instead. Never prints other MCP servers' `env` values.
  - TOML-safe (Codex): validates before & after with stdlib `tomllib` and updates only a bounded
    `# --- reelforge begin/end ---` block.
  - Creates a `0o600` `.bak` backup before atomic `os.replace` on `--apply`.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import tomllib
from pathlib import Path
from typing import Any

from reelforge import skills as skill_mod

ALL_TARGETS = ("claude", "codex", "cursor", "antigravity", "pi")
TOML_BEGIN = "# --- reelforge begin ---"
TOML_END = "# --- reelforge end ---"


def validate_sandbox_root(root: Path, *, home_dir: Path | None = None) -> Path:
    """Resolve `root` and refuse filesystem root, user home, or any ancestor of user home."""
    resolved = Path(root).expanduser().resolve()
    homes = {Path.home().resolve()}
    if home_dir is not None:
        homes.add(Path(home_dir).expanduser().resolve())
    if resolved == resolved.parent:
        raise ValueError("sandbox --root cannot be a filesystem root")
    for home in homes:
        if resolved == home or resolved in home.parents:
            raise ValueError("sandbox --root cannot be the home directory or its parent; choose a dedicated project folder")
    return resolved


def mcp_entry(sandbox: Path) -> dict[str, Any]:
    """Portable MCP server definition pinned to the active Python interpreter with -P."""
    return {
        "command": sys.executable,
        "args": ["-P", "-m", "reelforge", "mcp", "--root", str(sandbox)],
    }


def _toml_block(sandbox: Path) -> str:
    cmd = json.dumps(sys.executable, ensure_ascii=False)
    args = ", ".join(json.dumps(x, ensure_ascii=False) for x in ("-P", "-m", "reelforge", "mcp", "--root", str(sandbox)))
    return f"{TOML_BEGIN}\n[mcp_servers.reelforge]\ncommand = {cmd}\nargs = [{args}]\n{TOML_END}\n"


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Create or truncate a file atomically with 0o600 permissions (no world-readable race)."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(path), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
    except BaseException:
        with open(os.devnull, "wb"):
            pass
        raise
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _atomic_write_with_backup(path: Path, text: str) -> Path | None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bak: Path | None = None
    if path.exists():
        bak = path.with_name(f"{path.name}.{int(time.time())}.bak")
        _write_private_bytes(bak, path.read_bytes())
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    _write_private_bytes(tmp, text.replace("\r\n", "\n").encode("utf-8"))
    os.replace(tmp, path)
    return bak


def _plan_json_mcp(path: Path, entry: dict[str, Any], *, apply: bool) -> dict[str, Any]:
    """Merge `mcpServers.reelforge` into a standard JSON file without leaking or clobbering other entries."""
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except ValueError:
            return {
                "path": str(path),
                "status": "skipped_jsonc",
                "reason": "file contains comments or non-standard JSON; refusing to overwrite",
                "snippet": {"mcpServers": {"reelforge": entry}},
            }
        if not isinstance(data, dict):
            return {"path": str(path), "status": "skipped_invalid", "reason": "top-level JSON is not an object"}
    else:
        data = {}

    raw_servers = data.get("mcpServers")
    if raw_servers is not None and not isinstance(raw_servers, dict):
        return {"path": str(path), "status": "skipped_invalid", "reason": "mcpServers is not an object"}
    servers = dict(raw_servers or {})
    if servers.get("reelforge") == entry:
        return {"path": str(path), "status": "unchanged"}

    servers["reelforge"] = entry
    updated = {**data, "mcpServers": servers}
    if not apply:
        return {"path": str(path), "status": "would_update", "server_entry": entry}
    bak = _atomic_write_with_backup(path, json.dumps(updated, ensure_ascii=False, indent=2) + "\n")
    return {"path": str(path), "status": "updated", **({"backup": str(bak)} if bak else {})}


def _plan_codex_toml(path: Path, sandbox: Path, *, apply: bool) -> dict[str, Any]:
    block = _toml_block(sandbox)
    if path.exists():
        raw = path.read_text(encoding="utf-8")
        try:
            parsed = tomllib.loads(raw)
        except ValueError as e:
            return {"path": str(path), "status": "skipped_invalid_toml", "reason": str(e), "snippet": block}
        pattern = re.compile(rf"{re.escape(TOML_BEGIN)}.*?{re.escape(TOML_END)}\r?\n?", re.S)
        if pattern.search(raw):
            new_text = pattern.sub(lambda _: block, raw, count=1)
        elif "reelforge" in (parsed.get("mcp_servers") or {}):
            return {"path": str(path), "status": "skipped_existing_manual", "reason": "manual [mcp_servers.reelforge] already exists", "snippet": block}
        else:
            sep = "" if (not raw or raw.endswith("\n")) else "\n"
            new_text = raw + sep + "\n" + block
    else:
        new_text = block

    # Validate output TOML before touching disk
    try:
        tomllib.loads(new_text)
    except ValueError as e:
        return {"path": str(path), "status": "skipped_invalid_toml", "reason": str(e), "snippet": block}
    if path.exists() and new_text == path.read_text(encoding="utf-8"):
        return {"path": str(path), "status": "unchanged"}
    if not apply:
        return {"path": str(path), "status": "would_update", "block": block.strip()}
    bak = _atomic_write_with_backup(path, new_text)
    return {"path": str(path), "status": "updated", **({"backup": str(bak)} if bak else {})}


def setup_harnesses(
    sandbox_root: Path,
    *,
    targets: tuple[str, ...] = ALL_TARGETS,
    apply: bool = False,
    home_dir: Path | None = None,
    project_dir: Path | None = None,
) -> dict[str, Any]:
    """Plan or apply MCP + skills setup across selected AI coding harnesses."""
    home = (home_dir or Path.home()).resolve()
    sandbox = validate_sandbox_root(sandbox_root, home_dir=home)
    proj = (project_dir or Path.cwd()).resolve()
    entry = mcp_entry(sandbox)
    if apply:
        sandbox.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    for t in targets:
        if t not in ALL_TARGETS:
            raise ValueError(f"unknown harness {t!r}; choose {', '.join(ALL_TARGETS)}")
        if t == "claude":
            mcp_res = _plan_json_mcp(proj / ".mcp.json", entry, apply=apply)
            sk_dir = home / ".claude" / "skills"
        elif t == "codex":
            mcp_res = _plan_codex_toml(home / ".codex" / "config.toml", sandbox, apply=apply)
            sk_dir = home / ".agents" / "skills"
        elif t == "cursor":
            mcp_res = _plan_json_mcp(home / ".cursor" / "mcp.json", entry, apply=apply)
            sk_dir = home / ".cursor" / "skills"
        elif t == "antigravity":
            mcp_res = _plan_json_mcp(home / ".gemini" / "antigravity" / "mcp_config.json", entry, apply=apply)
            sk_dir = home / ".gemini" / "config" / "skills"
        else:  # pi
            mcp_res = {"path": str(home / ".pi" / "agent" / "settings.json"), "status": "manual_snippet", "snippet": {"mcpServers": {"reelforge": entry}}}
            sk_dir = home / ".agents" / "skills"

        if apply:
            sk_res = skill_mod.install(sk_dir)
        else:
            sk_res = {"dest": str(sk_dir), "status": "would_install_missing"}
        results[t] = {"mcp": mcp_res, "skills": sk_res}

    return {"mode": "apply" if apply else "dry_run", "sandbox_root": str(sandbox), "targets": results}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge harness", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("setup", help="plan or apply MCP + skills setup for AI harnesses (dry-run by default)")
    p.add_argument("--root", type=Path, required=True, help="project sandbox folder for MCP server (cannot be home or filesystem root)")
    p.add_argument("--targets", default=",".join(ALL_TARGETS), help=f"comma list from: {', '.join(ALL_TARGETS)}")
    p.add_argument("--apply", action="store_true", help="write configs and install missing skills (default is dry-run)")
    a = ap.parse_args(argv)
    try:
        chosen = tuple(x.strip().lower() for x in a.targets.split(",") if x.strip())
        res = setup_harnesses(a.root, targets=chosen, apply=a.apply)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
