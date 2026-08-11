"""Runtime smoke check: verify real modules import and construct outside pytest."""

import jarvis.main  # noqa: F401  (pulls in the full runtime dependency chain)
from jarvis.audio.capture import AudioCapture
from jarvis.hotkey.pushtotalk import to_pynput_hotkey
from jarvis.perception.screen import ScreenPerception  # noqa: F401
from jarvis.tools.registry import ToolRegistry

print("imports OK (main, audio, perception, hotkey, tools)")

assert to_pynput_hotkey("shift+j") == "<shift>+j"
assert to_pynput_hotkey("ctrl+alt+k") == "<ctrl>+<alt>+k"
print("hotkey parsing OK ->", to_pynput_hotkey("shift+j"))

capture = AudioCapture()
assert capture.sample_rate == 16000
assert capture.chunk_size == 512
print("VAD model loaded OK (16kHz / 512-sample windows)")

registry = ToolRegistry()
assert registry.get_all_tools_for_llm() == []
print("tool registry OK (empty, as expected for milestone 1)")

print("\nSMOKE CHECK PASSED")
