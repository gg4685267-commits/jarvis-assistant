"""The words this user actually says, handed to Whisper as a bias.

Whisper's base model mangles Hinglish and Indian names when left alone -
measured on this machine, with and without this hint, on the same clips:

    "Rahul ko message bhejo ki main late ho jaunga"
        plain:      "Rahul Komezsage, Beecho, Kaya Mainlate, Ho Jonga."
        with hint:  "Rahul ko message bhejo. Kaya main late ho jaunga."
    "...search Aditya Singh" (with background noise)
        plain:      "...search AditysC."
        with hint:  "...search Aditya Singh."

at the same speed (683-696 ms median either way). The hint is two things
faster-whisper supports directly: an `initial_prompt` written in romanised
Hinglish, which steers the *style* of the output (Latin script, Hinglish
spellings - what the fast-path router understands), and `hotwords`, which
bias specific *tokens*: the user's contact names, app names, the wake word.

This is the cheap, immediate form of fine-tuning: nothing is trained, and
adding a contact improves recognition of that name on the next utterance.

Privacy: only names and aliases are read from contacts - never numbers.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable, List, Optional

logger = logging.getLogger("jarvis.speech.vocabulary")

#: Style example, not content: it teaches the output format (romanised
#: Hinglish mixed with English) without naming anyone.
HINGLISH_PROMPT = (
    "Jarvis, YouTube pe gaane chala do. Didi ko message bhejo ki meeting late hai. "
    "Chrome kholo aur search karo. Open Spotify and play some music."
)

#: Phrases common in commands that Whisper tends to split or anglicise.
#: Whole phrases, not bare words: a lone "kholo" was measured pulling "ko"
#: towards "khol" ("mummy ko message" -> "mummy khol message"); the phrase
#: carries its context with it.
BASE_WORDS = (
    "Jarvis", "YouTube", "WhatsApp", "Chrome", "Spotify",
    "ko message bhejo ki", "ko bolo ki", "ke gaane chala do", "pe search karo",
    "Spotify pe", "Chrome kholo", "band karo", "Singh",
)

#: Whisper's prompt window is 224 tokens and half of it is reserved; keep the
#: hotword list well inside it so it is never silently truncated.
MAX_HOTWORDS = 40


def contact_names(path: Path) -> List[str]:
    """Names and aliases from config/contacts.json. Missing file -> []."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except Exception as e:
        logger.debug(f"contacts unreadable for vocabulary: {e}")
        return []
    names: List[str] = []
    for entry in data.get("contacts", []) if isinstance(data, dict) else []:
        if not isinstance(entry, dict):
            continue
        names.append(str(entry.get("name") or ""))
        names.extend(str(a) for a in entry.get("aliases") or [])
    return [n.strip() for n in names if n and n.strip()]


def build_hotwords(extra: Iterable[str] = ()) -> str:
    """Base words plus `extra` (names, apps), de-duplicated, order kept."""
    seen, out = set(), []
    for word in list(BASE_WORDS) + list(extra):
        key = word.strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(word.strip())
        if len(out) >= MAX_HOTWORDS:
            break
    return " ".join(out)


def for_jarvis(project_root: Path, apps: Optional[Iterable[str]] = None) -> dict:
    """The kwargs LocalSpeechToText takes: initial_prompt and hotwords."""
    names = contact_names(Path(project_root) / "config" / "contacts.json")
    return {
        "initial_prompt": HINGLISH_PROMPT,
        # Contacts first: a name is what a generic model gets wrong most.
        "hotwords": build_hotwords(names + list(apps or [])),
    }
