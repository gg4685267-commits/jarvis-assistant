"""File operations.

Reads are cheap and safe; writes are gated by risk; delete is always confirmed
and prefers the Recycle Bin over destroying data. `guard_path` is the shared
safety check — it refuses to touch Windows system directories no matter how the
LLM phrases the request.
"""

from __future__ import annotations

import asyncio
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from ...core.types import RiskLevel
from ..base import PolicyViolation, Tool, ToolContext, ToolError, ToolResult

MAX_READ_BYTES = 200_000

#: Directories that are never writable, regardless of permission level.
PROTECTED_ROOTS = (
    "c:\\windows",
    "c:\\program files",
    "c:\\program files (x86)",
    "c:\\programdata\\microsoft\\windows",
)


def resolve(raw: str) -> Path:
    """Expand and normalize a user-supplied path."""
    if not raw or not str(raw).strip():
        raise ToolError("path must not be empty")
    return Path(os.path.expandvars(str(raw).strip())).expanduser().resolve()


def guard_path(path: Path, *, writing: bool) -> None:
    """Refuse operations on protected system locations."""
    if not writing:
        return
    lowered = str(path).lower()
    for root in PROTECTED_ROOTS:
        if lowered.startswith(root):
            raise PolicyViolation(
                f"refusing to modify a protected system location: {path}"
            )


class SearchFilesTool(Tool):
    name = "search_files"
    # The planner shows the model only the first sentence of a description, so
    # sort_by has to live in it: an earlier version explained sorting in the
    # second sentence, the model never saw it, and "which PDF is biggest" came
    # back as "I cannot tell, the data has no sizes".
    description = (
        "Find files by glob pattern in a directory, where sort_by='size' or "
        "'modified' with details=true returns each file's size and date - the "
        "only way to answer which file is biggest, newest or smallest."
    )
    parameters = {
        "type": "object",
        "properties": {
            "directory": {"type": "string", "description": "Directory to search"},
            "pattern": {
                "type": "string",
                "description": "Glob pattern such as '*.txt' (default '*')",
            },
            "recursive": {"type": "boolean", "description": "Search subfolders"},
            "limit": {"type": "integer", "description": "Max results (default 50)"},
            "details": {
                "type": "boolean",
                "description": "Return size and modified date with each file",
            },
            "sort_by": {
                "type": "string",
                "description": "name | size | modified (largest/newest first)",
            },
        },
        "required": ["directory"],
    }
    risk = RiskLevel.SAFE
    category = "files"
    read_only = True

    #: Sorting by anything but name forces a stat() per file, which also means
    #: the caller wanted the numbers - so asking to sort implies details.
    SORT_KEYS = {"name", "size", "modified"}

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        directory = resolve(args["directory"])
        pattern = str(args.get("pattern") or "*")
        recursive = bool(args.get("recursive", False))
        limit = max(1, min(int(args.get("limit", 50)), 500))

        sort_by = str(args.get("sort_by") or "").lower().strip()
        if sort_by and sort_by not in self.SORT_KEYS:
            raise ToolError(
                f"cannot sort by {sort_by!r}; use one of {sorted(self.SORT_KEYS)}"
            )
        # Asking for the biggest file and getting back bare paths is a dead end:
        # the model has nothing to compare and correctly says so. Sorting is
        # therefore always accompanied by the numbers it sorted on.
        details = bool(args.get("details", False)) or sort_by in ("size", "modified")

        if not directory.is_dir():
            raise ToolError(f"not a directory: {directory}")

        def search() -> List[Path]:
            globber = directory.rglob if recursive else directory.glob
            found: List[Path] = []
            try:
                for item in globber(pattern):
                    if item.is_file():
                        found.append(item)
                        # An unsorted search can stop as soon as it has enough;
                        # a sorted one must see everything before it can know
                        # which the largest actually is.
                        if not sort_by and len(found) >= limit:
                            break
            except (PermissionError, OSError) as e:
                self.logger.debug(f"search stopped early: {e}")
            return found

        found = await asyncio.get_running_loop().run_in_executor(None, search)

        if not details and not sort_by:
            matches = [str(p) for p in found[:limit]]
            return ToolResult.success(
                self.name,
                output=matches,
                observation=f"found {len(matches)} file(s) matching {pattern!r}",
            )

        rows = []
        for path in found:
            try:
                stat = path.stat()
            except OSError:
                # A file that vanished between the glob and the stat is simply
                # not there any more; reporting it with a made-up size is worse.
                continue
            rows.append(
                {
                    "path": str(path),
                    "name": path.name,
                    "size_bytes": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(
                        timespec="seconds"
                    ),
                }
            )

        if sort_by == "size":
            rows.sort(key=lambda r: r["size_bytes"], reverse=True)
        elif sort_by == "modified":
            rows.sort(key=lambda r: r["modified"], reverse=True)
        elif sort_by == "name":
            rows.sort(key=lambda r: r["name"].lower())

        rows = rows[:limit]
        biggest = f", largest {rows[0]['name']}" if sort_by == "size" and rows else ""
        return ToolResult.success(
            self.name,
            output=rows,
            observation=(
                f"found {len(rows)} file(s) matching {pattern!r}{biggest}"
            ),
        )


class ReadFileTool(Tool):
    name = "read_file"
    description = "Read the contents of a text file."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to read"},
            "max_bytes": {"type": "integer", "description": "Truncate after N bytes"},
        },
        "required": ["path"],
    }
    risk = RiskLevel.LOW
    category = "files"
    read_only = True

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = resolve(args["path"])
        limit = min(int(args.get("max_bytes", MAX_READ_BYTES)), MAX_READ_BYTES)

        if not path.exists():
            raise ToolError(f"file does not exist: {path}")
        if not path.is_file():
            raise ToolError(f"not a file: {path}")

        size = path.stat().st_size
        try:
            content = path.read_text(encoding="utf-8", errors="replace")[:limit]
        except OSError as e:
            raise ToolError(f"could not read {path.name}: {e}")

        truncated = size > limit
        return ToolResult.success(
            self.name,
            output=content,
            observation=(
                f"read {path.name} ({size} bytes"
                f"{', truncated' if truncated else ''})"
            ),
            truncated=truncated,
        )


class CreateDirectoryTool(Tool):
    name = "create_directory"
    description = "Create a folder, including any parent folders it needs."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Folder to create"},
        },
        "required": ["path"],
    }
    risk = RiskLevel.MEDIUM
    category = "files"

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = resolve(args["path"])
        guard_path(path, writing=True)

        if path.is_file():
            raise ToolError(f"{path} already exists and is a file, not a folder")

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=str(path), observation=f"would create {path.name}/"
            )

        existed = path.is_dir()
        try:
            path.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise ToolError(f"could not create {path}: {e}")

        if not path.is_dir():
            raise ToolError(f"{path} was not created")

        return ToolResult.success(
            self.name,
            output=str(path),
            observation=(
                f"{path.name}/ already existed" if existed
                else f"created folder {path}"
            ),
        )


class CreateFileTool(Tool):
    name = "create_file"
    description = "Create a new text file, or overwrite one that already exists."
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File to write"},
            "content": {"type": "string", "description": "Text content"},
            "overwrite": {
                "type": "boolean",
                "description": "Allow replacing an existing file (default false)",
            },
        },
        "required": ["path", "content"],
    }
    risk = RiskLevel.MEDIUM
    category = "files"

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = resolve(args["path"])
        content = str(args["content"])
        overwrite = bool(args.get("overwrite", False))

        guard_path(path, writing=True)

        if path.exists() and not overwrite:
            raise ToolError(
                f"{path.name} already exists; pass overwrite=true to replace it"
            )

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=str(path), observation=f"would write {path.name}"
            )

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as e:
            raise ToolError(f"could not write {path}: {e}")

        if not path.is_file():
            raise ToolError(f"{path} was not created")

        written = path.stat().st_size
        return ToolResult.success(
            self.name,
            output={"path": str(path), "bytes": written},
            observation=f"wrote {written} bytes to {path.name}",
        )


class CopyFileTool(Tool):
    name = "copy_file"
    description = "Copy a file or folder to a new location."
    parameters = {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "What to copy"},
            "destination": {"type": "string", "description": "Where to copy it"},
        },
        "required": ["source", "destination"],
    }
    risk = RiskLevel.MEDIUM
    category = "files"

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        source = resolve(args["source"])
        destination = resolve(args["destination"])

        if not source.exists():
            raise ToolError(f"source does not exist: {source}")
        guard_path(destination, writing=True)

        if destination.is_dir():
            destination = destination / source.name
        if destination.exists():
            raise ToolError(f"destination already exists: {destination}")

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=str(destination),
                observation=f"would copy {source.name} to {destination}",
            )

        try:
            if source.is_dir():
                shutil.copytree(source, destination)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        except OSError as e:
            raise ToolError(f"copy failed: {e}")

        if not destination.exists():
            raise ToolError("copy reported success but destination is missing")

        return ToolResult.success(
            self.name,
            output={"source": str(source), "destination": str(destination)},
            observation=f"copied {source.name} to {destination}",
        )


class MoveFileTool(Tool):
    name = "move_file"
    description = (
        "Move or rename a file or folder. Renaming is moving within the same folder."
    )
    parameters = {
        "type": "object",
        "properties": {
            "source": {"type": "string", "description": "What to move"},
            "destination": {"type": "string", "description": "New path or folder"},
        },
        "required": ["source", "destination"],
    }
    risk = RiskLevel.HIGH  # moving can lose track of data; confirm it
    category = "files"
    capability = "file_move"

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        source = resolve(args["source"])
        destination = resolve(args["destination"])

        if not source.exists():
            raise ToolError(f"source does not exist: {source}")
        guard_path(source, writing=True)
        guard_path(destination, writing=True)

        if destination.is_dir():
            destination = destination / source.name
        if destination.exists():
            raise ToolError(f"destination already exists: {destination}")

        if ctx.dry_run:
            return ToolResult.success(
                self.name,
                output=str(destination),
                observation=f"would move {source.name} to {destination}",
            )

        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(source), str(destination))
        except OSError as e:
            raise ToolError(f"move failed: {e}")

        if source.exists() or not destination.exists():
            raise ToolError("move did not complete cleanly")

        return ToolResult.success(
            self.name,
            output={"source": str(source), "destination": str(destination)},
            observation=f"moved {source.name} to {destination}",
        )


class DeleteFileTool(Tool):
    name = "delete_file"
    description = (
        "Delete a file or folder. Sends it to the Recycle Bin when possible so "
        "it can be recovered. Always requires confirmation."
    )
    parameters = {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "What to delete"},
            "permanent": {
                "type": "boolean",
                "description": "Bypass the Recycle Bin (default false)",
            },
        },
        "required": ["path"],
    }
    risk = RiskLevel.CRITICAL
    category = "files"
    capability = "file_delete"
    always_confirm = True

    async def run(self, args: Dict[str, Any], ctx: ToolContext) -> ToolResult:
        path = resolve(args["path"])
        permanent = bool(args.get("permanent", False))

        if not path.exists():
            raise ToolError(f"does not exist: {path}")
        guard_path(path, writing=True)

        if path.is_dir() and path.parent == path:
            raise PolicyViolation("refusing to delete a drive root")

        if ctx.dry_run:
            return ToolResult.success(
                self.name, output=str(path), observation=f"would delete {path}"
            )

        recycled = False
        if not permanent:
            recycled = await self._recycle(path)

        if not recycled:
            try:
                if path.is_dir():
                    shutil.rmtree(path)
                else:
                    path.unlink()
            except OSError as e:
                raise ToolError(f"delete failed: {e}")

        if path.exists():
            raise ToolError(f"{path} still exists after delete")

        how = "to the Recycle Bin" if recycled else "permanently"
        return ToolResult.success(
            self.name,
            output={"path": str(path), "recycled": recycled},
            observation=f"deleted {path.name} {how}",
        )

    async def _recycle(self, path: Path) -> bool:
        """Try the Recycle Bin via the shell. Returns False if unavailable."""
        script = (
            "Add-Type -AssemblyName Microsoft.VisualBasic; "
            f"[Microsoft.VisualBasic.FileIO.FileSystem]::Delete"
            f"{'Directory' if path.is_dir() else 'File'}"
            f"('{path}', 'OnlyErrorDialogs', 'SendToRecycleBin')"
        )
        try:
            process = await asyncio.create_subprocess_exec(
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                script,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.wait_for(process.wait(), timeout=15)
            return process.returncode == 0 and not path.exists()
        except (asyncio.TimeoutError, OSError) as e:
            self.logger.debug(f"Recycle Bin unavailable: {e}")
            return False
