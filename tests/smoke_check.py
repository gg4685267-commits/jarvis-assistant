"""Runtime smoke check: verify the real modules import and construct outside pytest.

This exercises the live dependency chain (audio, perception, tools, brain,
memory, automation) the way starting JARVIS does, so a packaging or import
regression is caught even when the mocked unit tests pass.
"""

import asyncio
import tempfile
from pathlib import Path

import jarvis.main  # noqa: F401  (pulls in the full runtime dependency chain)
from jarvis.audio.capture import AudioCapture
from jarvis.automation import AutomationEngine, Rule, TimeTrigger, Action
from jarvis.brain.models import build_default_router
from jarvis.context.engine import ContextEngine
from jarvis.hotkey.pushtotalk import to_pynput_hotkey
from jarvis.memory.store import MemoryStore
from jarvis.planner.perception.screen import ScreenPerception  # noqa: F401
from jarvis.tasks.action_engine import ActionEngine
from jarvis.tools.catalog import build_registry

print("imports OK (main, audio, perception, hotkey, tools, brain, memory, automation)")

assert to_pynput_hotkey("shift+j") == "<shift>+j"
assert to_pynput_hotkey("ctrl+alt+k") == "<ctrl>+<alt>+k"
print("hotkey parsing OK ->", to_pynput_hotkey("shift+j"))

capture = AudioCapture()
assert capture.sample_rate == 16000
assert capture.chunk_size == 512
print("VAD model loaded OK (16kHz / 512-sample windows)")

registry = build_registry(include_browser=False)
tool_names = sorted(registry.tools)
assert len(tool_names) >= 19, f"expected the full catalog, got {len(tool_names)}"
gated = [row["name"] for row in registry.list_tools() if row["confirms"]]
print(f"tool catalog OK ({len(tool_names)} tools, {len(gated)} require approval)")

router = build_default_router()
assert len(router.providers) == 3
print("model router OK ->", [p.name for p in router.providers])

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
    root = Path(tmp)

    memory = MemoryStore(db_path=str(root / "memory.db"))
    print("memory OK ->", memory.export_state()["embedder"], "embedder")

    engine = ActionEngine(
        llm=object(), project_root=root, include_browser=False, memory=memory
    )
    assert engine.memory is memory
    assert engine.engine.memory is memory, "task engine must be wired to memory"
    assert engine.engine.bus is not None, "task engine must be wired to the bus"
    assert engine.engine.store is not None, "task engine must persist state"
    assert engine.engine.metrics is not None, "task engine must record metrics"
    print("action engine OK (memory + bus + task store + metrics all wired)")

    context = asyncio.run(engine.context_engine.build(request="smoke test"))
    assert "Time:" in context.render()
    print("context engine OK ->", context.render().splitlines()[0])

    automation = AutomationEngine(engine)
    automation.add(
        Rule(
            name="smoke",
            trigger=TimeTrigger(every_seconds=0),
            action=Action(tool="list_windows", args={}),
            cooldown_seconds=0,
        )
    )
    fired = asyncio.run(automation.tick())
    assert len(fired) == 1, "automation rule should have fired once"
    print("automation OK ->", fired[0]["outcome"][:60])

print("\nSMOKE CHECK PASSED")
