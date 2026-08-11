"""Environment stage - hardware, screen, installed software, project directories.

This stage reads the most personal data of the whole sequence: what you have
installed and where your work lives. Every item is surfaced as its own finding
so it can be rejected individually. Nothing here is stored unless accepted.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from ..profile import (
    CalibrationFinding,
    FindingSource,
    Sensitivity,
    SystemBaseline,
    UserProfile,
)
from .base import CalibrationStage

#: Tools worth knowing about when planning developer workflows.
DEV_TOOLS = [
    "git",
    "node",
    "npm",
    "python",
    "docker",
    "code",
    "gh",
    "cargo",
    "go",
    "java",
]

#: Directories that are never scanned for projects.
SKIP_DIRS = {
    "AppData",
    "node_modules",
    ".venv",
    "venv",
    "__pycache__",
    ".cache",
    "Windows",
    "Program Files",
}


class EnvironmentStage(CalibrationStage):
    name = "environment"
    title = "Environment"
    purpose = "So I know what this machine can do and what you work on."

    async def collect(self, profile: UserProfile) -> List[CalibrationFinding]:
        baseline = self.detect_baseline()

        findings = [
            CalibrationFinding(
                key="baseline_summary",
                label="This machine",
                value=baseline.summary(),
                source=FindingSource.DETECTED,
                detail="Determines which local models can run and how fast.",
            ),
            CalibrationFinding(
                key="screen_resolution",
                label="Display",
                value=baseline.screen_resolution,
                source=FindingSource.DETECTED,
                detail="Used for screen perception and pointer accuracy.",
            ),
        ]

        vram = baseline.vram_gb
        if vram:
            findings.append(
                CalibrationFinding(
                    key="local_model_budget",
                    label="Local model size that fits your GPU",
                    value=self._model_recommendation(vram),
                    source=FindingSource.DETECTED,
                    detail=f"Based on {vram:.0f}GB of VRAM.",
                )
            )

        dev_tools = self._detect_dev_tools()
        findings.append(
            CalibrationFinding(
                key="dev_tools",
                label="Developer tools on PATH",
                value=dev_tools,
                source=FindingSource.DETECTED,
                sensitivity=Sensitivity.PERSONAL,
                detail="Tells me which build and version-control commands are available.",
            )
        )

        apps = self._detect_installed_apps()
        findings.append(
            CalibrationFinding(
                key="known_apps",
                label="Applications I can launch by name",
                value=apps,
                source=FindingSource.DETECTED,
                sensitivity=Sensitivity.PERSONAL,
                detail=(
                    f"Read from your Start Menu ({len(apps)} found). "
                    "Reject this if you would rather I not keep a list of your software."
                ),
            )
        )

        projects = self._detect_project_dirs()
        findings.append(
            CalibrationFinding(
                key="project_dirs",
                label="Project folders",
                value=projects,
                source=FindingSource.DETECTED,
                sensitivity=Sensitivity.SENSITIVE,
                detail=(
                    "Git repositories found in your usual folders. I only read these "
                    "when you ask me to. Reject to keep your code out of my context entirely."
                ),
            )
        )

        findings.append(
            CalibrationFinding(
                key="screen_perception",
                label="Watch my screen continuously",
                value=True,
                source=FindingSource.ASKED,
                sensitivity=Sensitivity.SENSITIVE,
                detail=(
                    "Lets me notice what you are working on and help unprompted. "
                    "A tray indicator stays visible whenever this is active, and "
                    "windows matching your blocked list are never captured."
                ),
            )
        )
        findings.append(
            CalibrationFinding(
                key="perception_blocklist",
                label="Never capture windows matching",
                value=["password", "bank", "wallet", "incognito", "private"],
                source=FindingSource.ASKED,
                detail="Case-insensitive match against the window title.",
            )
        )

        return findings

    # ---- detection helpers -------------------------------------------------

    def detect_baseline(self) -> SystemBaseline:
        """Snapshot the hardware. Safe to call independently of calibration."""
        baseline = SystemBaseline(
            os_name=platform.system(),
            os_version=platform.release(),
            cpu=platform.processor() or platform.machine(),
            cpu_cores=os.cpu_count(),
            python_version=platform.python_version(),
        )

        baseline.ram_gb = self._detect_ram_gb()
        baseline.gpus, baseline.vram_gb = self._detect_gpus()
        baseline.disk_free_gb = self._detect_disk_free_gb()
        baseline.screen_resolution = self._detect_resolution()
        return baseline

    def _detect_ram_gb(self) -> Optional[float]:
        try:
            import ctypes

            class MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatusEx()
            status.dwLength = ctypes.sizeof(MemoryStatusEx)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return round(status.ullTotalPhys / (1024**3), 1)
        except Exception as e:
            self.logger.debug(f"RAM detection failed: {e}")
            return None

    def _detect_gpus(self) -> tuple[List[str], Optional[float]]:
        try:
            output = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if output.returncode != 0:
                return [], None

            names: List[str] = []
            vram: Optional[float] = None
            for line in output.stdout.strip().splitlines():
                if not line.strip():
                    continue
                name, _, mem = line.partition(",")
                names.append(name.strip())
                if vram is None:
                    digits = "".join(c for c in mem if c.isdigit())
                    if digits:
                        vram = round(int(digits) / 1024, 1)
            return names, vram
        except Exception as e:
            self.logger.debug(f"GPU detection failed: {e}")
            return [], None

    def _detect_disk_free_gb(self) -> Optional[float]:
        try:
            usage = shutil.disk_usage(Path.home().anchor or "C:\\")
            return round(usage.free / (1024**3), 1)
        except Exception:
            return None

    def _detect_resolution(self) -> str:
        try:
            import mss

            with mss.MSS() as sct:
                monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
                return f"{monitor['width']}x{monitor['height']}"
        except Exception as e:
            self.logger.debug(f"Resolution detection failed: {e}")
            return "unknown"

    def _detect_dev_tools(self) -> List[str]:
        return [tool for tool in DEV_TOOLS if shutil.which(tool)]

    def _detect_installed_apps(self, limit: int = 60) -> List[str]:
        """Read application names from Start Menu shortcuts."""
        roots = [
            Path(os.environ.get("APPDATA", ""))
            / "Microsoft/Windows/Start Menu/Programs",
            Path(os.environ.get("PROGRAMDATA", ""))
            / "Microsoft/Windows/Start Menu/Programs",
        ]

        apps: set[str] = set()
        for root in roots:
            if not root.is_dir():
                continue
            try:
                for shortcut in root.rglob("*.lnk"):
                    apps.add(shortcut.stem)
                    if len(apps) >= limit:
                        break
            except Exception as e:
                self.logger.debug(f"App scan failed for {root}: {e}")

        return sorted(apps)

    def _detect_project_dirs(self, max_results: int = 25) -> List[str]:
        """Find git repositories in the usual places, shallowly."""
        home = Path.home()
        roots = [home / "Documents", home / "Desktop", home / "Projects", home / "code"]

        found: List[str] = []
        for root in roots:
            if not root.is_dir():
                continue
            try:
                for candidate in root.iterdir():
                    if len(found) >= max_results:
                        break
                    if not candidate.is_dir() or candidate.name in SKIP_DIRS:
                        continue
                    if (candidate / ".git").exists():
                        found.append(str(candidate))
            except PermissionError:
                continue
            except Exception as e:
                self.logger.debug(f"Project scan failed for {root}: {e}")

        return found

    @staticmethod
    def _model_recommendation(vram_gb: float) -> str:
        if vram_gb >= 24:
            return "up to 70B (Q4) - full size models"
        if vram_gb >= 12:
            return "up to 14B (Q4)"
        if vram_gb >= 8:
            return "up to 8B (Q4)"
        if vram_gb >= 6:
            return "7-8B (Q4_K_M) - e.g. qwen2.5-7b-instruct"
        return "3B or smaller, or run on CPU"
