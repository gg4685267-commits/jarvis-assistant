"""Keep JARVIS running: `python -m jarvis.supervise`.

On 2026-10-05 at 00:08 JARVIS stopped - no error in the log, no restart -
and stayed down for a day and a half while it was believed to be running.
This runs `python -m jarvis.main` as a child and starts it again when it
dies, with a growing pause so a crash loop cannot spin the CPU.

Rules:
- exit code 0 (Ctrl+C, "shut down") is a decision, not a crash: no restart;
- any other exit, including a native crash, restarts after 3, 6, 12 ... 60 s;
- 5 crashes inside 10 minutes means something is badly wrong: it stops and
  says so, rather than restarting forever;
- every start and exit goes to logs/supervisor.log, so "was it running?"
  has an answer.

Arguments after `--` go to jarvis.main unchanged.
"""

from __future__ import annotations

import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOG = PROJECT_ROOT / "logs" / "supervisor.log"


@dataclass
class RestartPolicy:
    first_delay_s: float = 3.0
    max_delay_s: float = 60.0
    window_s: float = 600.0
    max_crashes_in_window: int = 5
    crashes: List[float] = field(default_factory=list)

    def after_exit(self, code: int, now: float) -> Optional[float]:
        """Seconds to wait before restarting, or None to stop."""
        if code == 0:
            return None
        self.crashes = [t for t in self.crashes if now - t < self.window_s] + [now]
        if len(self.crashes) >= self.max_crashes_in_window:
            return None
        return min(self.max_delay_s, self.first_delay_s * 2 ** (len(self.crashes) - 1))

    def gave_up(self) -> bool:
        return len(self.crashes) >= self.max_crashes_in_window


def log(message: str, path: Optional[Path] = None) -> None:
    path = path or LOG
    line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
    print(f"[supervisor] {message}", flush=True)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def supervise(
    args: Sequence[str] = (),
    run: Optional[Callable[[List[str]], int]] = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    policy: Optional[RestartPolicy] = None,
) -> int:
    command = [sys.executable, "-m", "jarvis.main", *args]
    run = run or (lambda cmd: subprocess.call(cmd, cwd=PROJECT_ROOT))
    policy = policy or RestartPolicy()
    starts = 0
    while True:
        starts += 1
        log(f"starting JARVIS (start #{starts})")
        try:
            code = run(command)
        except KeyboardInterrupt:
            log("stopped by Ctrl+C")
            return 0
        delay = policy.after_exit(code, clock())
        if delay is None:
            if code == 0:
                log("JARVIS exited cleanly - not restarting")
            else:
                log(f"JARVIS crashed {len(policy.crashes)} times in "
                    f"{int(policy.window_s // 60)} minutes (last exit code {code}) - "
                    "giving up. See logs/jarvis.log and logs/crash.log.")
            return code
        log(f"JARVIS exited with code {code} - restarting in {delay:.0f} s")
        try:
            sleep(delay)
        except KeyboardInterrupt:
            log("stopped by Ctrl+C")
            return 0


def main(argv: Sequence[str] = ()) -> int:
    argv = list(argv)
    passthrough = argv[argv.index("--") + 1:] if "--" in argv else []
    return supervise(passthrough)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
