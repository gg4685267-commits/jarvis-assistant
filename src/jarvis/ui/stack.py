"""What the "Stack" panel shows: the vault, Hermes, REA and colibri at a glance.

Everything returned is **metadata**: note names and counts, which servers are
configured, which tools exist on disk, whether a local server answers. Note
*contents*, Hermes's credentials and its other settings are never read into the
result. The HUD is a local display; it should not become a way to read the
vault.

Cheap by design: the panel polls every few seconds, so the whole result is
cached for a short time and the one network probe has a half-second timeout.
"""

from __future__ import annotations

import os
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

CACHE_TTL_S = 5.0
RECENT_NOTES = 6
MAX_FILES_SCANNED = 5000
PROBE_TIMEOUT_S = 0.5

_cache: Dict[str, Any] = {"at": 0.0, "key": None, "value": None}


def _vault_info(vault: Path) -> Dict[str, Any]:
    if not vault.is_dir():
        return {"path": str(vault), "exists": False, "notes": 0, "recent": []}
    found: List[Path] = []
    for root, dirs, files in os.walk(vault):
        dirs[:] = [d for d in dirs if not d.startswith(".")]  # skip .obsidian, .git
        for name in files:
            if name.lower().endswith(".md"):
                found.append(Path(root) / name)
        if len(found) >= MAX_FILES_SCANNED:
            break
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    recent = [
        {
            "name": p.stem,
            "folder": p.parent.relative_to(vault).as_posix() if p.parent != vault else "",
            "modified": int(p.stat().st_mtime),
        }
        for p in found[:RECENT_NOTES]
    ]
    return {"path": str(vault), "exists": True, "notes": len(found), "recent": recent}


def _hermes_info(binary: Optional[Path], config: Optional[Path]) -> Dict[str, Any]:
    servers: List[str] = []
    if config and config.is_file():
        try:
            import yaml

            data = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
            raw = data.get("mcp_servers") or {}
            servers = sorted(str(name) for name in raw) if isinstance(raw, dict) else []
        except Exception:  # an unreadable config is "unknown", never an error panel
            servers = []
    return {"installed": bool(binary and binary.is_file()), "mcp_servers": servers}


def _rea_info(tools_dir: Path) -> Dict[str, Any]:
    return {
        "jdk": any(tools_dir.glob("jdk-*")),
        "ghidra": any(tools_dir.glob("ghidra_*")),
        "jadx": any(tools_dir.glob("jadx-headless-mcp-*.jar")),
    }


def _colibri_info(base_url: str) -> Dict[str, Any]:
    if not base_url:
        return {"configured": False, "up": False}
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    try:
        with urllib.request.urlopen(root + "/health", timeout=PROBE_TIMEOUT_S) as response:
            return {"configured": True, "up": 200 <= response.status < 300}
    except Exception:
        return {"configured": True, "up": False}


def collect_stack(
    *,
    vault: Optional[Path] = None,
    hermes_binary: Optional[Path] = None,
    hermes_config: Optional[Path] = None,
    rea_tools: Optional[Path] = None,
    colibri_url: Optional[str] = None,
    ttl: float = CACHE_TTL_S,
) -> Dict[str, Any]:
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    vault = vault if vault is not None else Path(os.environ.get("JARVIS_VAULT", r"D:\jarvis-vault"))
    hermes_binary = hermes_binary if hermes_binary is not None else local / "hermes" / "bin" / "hermes.exe"
    hermes_config = hermes_config if hermes_config is not None else local / "hermes" / "config.yaml"
    rea_tools = rea_tools if rea_tools is not None else Path(os.environ.get("JARVIS_REA_TOOLS", r"D:\rea-tools"))
    colibri_url = colibri_url if colibri_url is not None else os.environ.get("JARVIS_COLIBRI_BASE_URL", "")

    key = (str(vault), str(hermes_binary), str(hermes_config), str(rea_tools), colibri_url)
    now = time.monotonic()
    if _cache["key"] == key and now - _cache["at"] < ttl and _cache["value"] is not None:
        return _cache["value"]

    value = {
        "ok": True,
        "vault": _vault_info(vault),
        "hermes": _hermes_info(hermes_binary, hermes_config),
        "rea": _rea_info(rea_tools),
        "colibri": _colibri_info(colibri_url),
    }
    _cache.update(at=now, key=key, value=value)
    return value
