"""Environment readiness check: mic, LM Studio, and API key."""

import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from jarvis.audio.capture import AudioCapture

PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


async def main() -> int:
    ready = True

    capture = AudioCapture(vad_enabled=False)
    if await capture.test_device():
        print("[OK]   microphone available")
    else:
        print("[FAIL] microphone unavailable")
        ready = False

    from jarvis.llm.client import LMStudioClient

    base_url = os.getenv("LM_STUDIO_BASE_URL", "http://localhost:1234/v1")
    model = os.getenv("LM_STUDIO_MODEL", "qwen2.5-7b-instruct")
    if await LMStudioClient(base_url=base_url, model=model).health_check():
        print(f"[OK]   LM Studio responding at {base_url} (model: {model})")
    else:
        print(f"[FAIL] LM Studio not reachable at {base_url}")
        print("       -> start LM Studio, load a model, enable the local server")
        ready = False

    if os.getenv("OPENAI_API_KEY", "").startswith("sk-"):
        print("[OK]   OPENAI_API_KEY present")
    else:
        print("[FAIL] OPENAI_API_KEY missing (needed for speech-to-text and text-to-speech)")
        print("       -> copy .env.example to .env and fill in your key")
        ready = False

    print("\nREADY TO RUN" if ready else "\nNOT READY - resolve the [FAIL] items above")
    return 0 if ready else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
