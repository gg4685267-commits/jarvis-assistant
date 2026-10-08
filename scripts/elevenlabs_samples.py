"""Hear candidate ElevenLabs voices for JARVIS, then pick one.

    python scripts/elevenlabs_samples.py --list            British male voices: yours + the shared library
    python scripts/elevenlabs_samples.py                   play up to 3 British male voices from your library
    python scripts/elevenlabs_samples.py VOICE_ID ...      play these voices
    python scripts/elevenlabs_samples.py --add OWNER:VOICE add a shared-library voice to your library first

Then set JARVIS_ELEVENLABS_VOICE=<voice_id> and JARVIS_TTS=elevenlabs in .env.

Reads ELEVENLABS_API_KEY from .env. Each voice costs about 250 characters of
quota (three lines: English, Hinglish, Hindi). The lines avoid the wake word,
so a playing sample cannot wake the running assistant.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import winsound
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jarvis.speech import elevenlabs_tts  # noqa: E402

LINES = [
    "Good evening, sir. All systems are online, and your inbox has three messages "
    "worth your attention. Shall I begin?",
    # How he will often hear it: romanised Hinglish, then Devanagari Hindi.
    "Haan sir, kal subah nau baje aapka exam hai. Main alarm laga doon?",
    "जी सर, सारे सिस्टम ठीक चल रहे हैं।",
]


def client(key: str) -> httpx.Client:
    return httpx.Client(base_url=elevenlabs_tts.API_URL, headers={"xi-api-key": key}, timeout=30)


def british_males(http: httpx.Client) -> list[dict]:
    voices = http.get("/voices").raise_for_status().json()["voices"]
    return [
        v for v in voices
        if (v.get("labels") or {}).get("accent", "").lower() in ("british", "english")
        and (v.get("labels") or {}).get("gender", "").lower() == "male"
    ]


def shared(http: httpx.Client) -> list[dict]:
    query = {"gender": "male", "accent": "british", "search": "butler", "page_size": 10}
    return http.get("/shared-voices", params=query).raise_for_status().json().get("voices", [])


def play(http: httpx.Client, voice_id: str, name: str) -> None:
    for n, line in enumerate(LINES):
        say(http, voice_id, f"{name} #{n + 1}", line)


def say(http: httpx.Client, voice_id: str, name: str, line: str) -> None:
    r = http.post(
        f"/text-to-speech/{voice_id}",
        params={"output_format": f"pcm_{elevenlabs_tts.SAMPLE_RATE}"},
        json={
            "text": line,
            "model_id": elevenlabs_tts.DEFAULT_MODEL,
            "voice_settings": elevenlabs_tts.VOICE_SETTINGS,
            "language_code": elevenlabs_tts.language_of(line),
        },
    )
    if r.status_code != 200:
        print(f"  {name}: failed ({r.status_code} {r.text[:120]})")
        return
    path = Path(tempfile.gettempdir()) / f"jarvis_sample_{voice_id}_{abs(hash(line)) % 1000}.wav"
    path.write_bytes(elevenlabs_tts.pcm_to_wav(r.content, elevenlabs_tts.SAMPLE_RATE))
    print(f"  playing {name}  ({voice_id})")
    winsound.PlaySound(str(path), winsound.SND_FILENAME)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("voice_ids", nargs="*")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--add", metavar="OWNER:VOICE")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    key = elevenlabs_tts.api_key()
    if not elevenlabs_tts.key_looks_valid(key):
        print("ELEVENLABS_API_KEY is missing, or is the key ID. The secret key starts with sk_.")
        return 1
    http = client(key)

    if args.add:
        owner, voice = args.add.split(":", 1)
        r = http.post(f"/voices/add/{owner}/{voice}", json={"new_name": f"JARVIS candidate {voice[:6]}"})
        print(r.status_code, r.text[:200])
        return 0 if r.status_code == 200 else 1

    if args.list:
        print("Your library (British male):")
        for v in british_males(http):
            print(f"  {v['voice_id']}  {v['name']}  {v.get('labels')}")
        print("\nShared library, 'butler' (add with --add OWNER:VOICE):")
        for v in shared(http):
            print(f"  {v['public_owner_id']}:{v['voice_id']}  {v['name']}  {v.get('description', '')[:70]}")
        return 0

    picks = [(vid, vid) for vid in args.voice_ids] or [(v["voice_id"], v["name"]) for v in british_males(http)[:3]]
    if not picks:
        print("No British male voices in your library. Try --list.")
        return 1
    for voice_id, name in picks:
        play(http, voice_id, name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
