"""What "open X" means when X is not an application name.

Measured on 2026-10-08 with scripts/real_tasks.py: every one of these reached
`open_application` as one long "app name" and failed with "could not find an
application named ...":

    open bluetooth settings                      -> a Settings page
    open the latest pdf in my downloads          -> the newest PDF there
    open the jarvis-assistant folder in vs code  -> that folder, in that app
    open downloads                               -> the folder, in Explorer

`understand(text)` turns such a phrase into an `OpenRequest`, or returns None
so the caller carries on with ordinary app lookup. It only reads the disk and
the registry; launching is the caller's job.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple


@dataclass(frozen=True)
class OpenRequest:
    kind: str           # "settings" | "folder" | "file" | "in_app"
    target: str         # ms-settings URI, or a path
    app: str = ""       # for "in_app": the launch target of the app
    label: str = ""     # what to call it in the reply


# ---- Settings pages ------------------------------------------------------------

#: Spoken name -> Settings page. ms-settings URIs are documented by Microsoft.
SETTINGS_PAGES: Dict[str, str] = {
    "bluetooth": "ms-settings:bluetooth",
    "devices": "ms-settings:bluetooth",
    "wifi": "ms-settings:network-wifi",
    "wi-fi": "ms-settings:network-wifi",
    "wi fi": "ms-settings:network-wifi",
    "wireless": "ms-settings:network-wifi",
    "network": "ms-settings:network",
    "internet": "ms-settings:network",
    "vpn": "ms-settings:network-vpn",
    "hotspot": "ms-settings:network-mobilehotspot",
    "mobile hotspot": "ms-settings:network-mobilehotspot",
    "airplane mode": "ms-settings:network-airplanemode",
    "display": "ms-settings:display",
    "screen": "ms-settings:display",
    "brightness": "ms-settings:display",
    "night light": "ms-settings:nightlight",
    "sound": "ms-settings:sound",
    "audio": "ms-settings:sound",
    "volume": "ms-settings:sound",
    "notifications": "ms-settings:notifications",
    "notification": "ms-settings:notifications",
    "focus": "ms-settings:quiethours",
    "battery": "ms-settings:batterysaver",
    "power": "ms-settings:powersleep",
    "storage": "ms-settings:storagesense",
    "apps": "ms-settings:appsfeatures",
    "installed apps": "ms-settings:appsfeatures",
    "default apps": "ms-settings:defaultapps",
    "startup apps": "ms-settings:startupapps",
    "startup": "ms-settings:startupapps",
    "update": "ms-settings:windowsupdate",
    "windows update": "ms-settings:windowsupdate",
    "updates": "ms-settings:windowsupdate",
    "privacy": "ms-settings:privacy",
    "microphone": "ms-settings:privacy-microphone",
    "mic": "ms-settings:privacy-microphone",
    "camera": "ms-settings:privacy-webcam",
    "location": "ms-settings:privacy-location",
    "mouse": "ms-settings:mousetouchpad",
    "touchpad": "ms-settings:devices-touchpad",
    "keyboard": "ms-settings:typing",
    "typing": "ms-settings:typing",
    "language": "ms-settings:regionlanguage",
    "date and time": "ms-settings:dateandtime",
    "time": "ms-settings:dateandtime",
    "personalization": "ms-settings:personalization",
    "wallpaper": "ms-settings:personalization-background",
    "background": "ms-settings:personalization-background",
    "themes": "ms-settings:themes",
    "theme": "ms-settings:themes",
    "lock screen": "ms-settings:lockscreen",
    "accounts": "ms-settings:yourinfo",
    "account": "ms-settings:yourinfo",
    "sign in": "ms-settings:signinoptions",
    "sign-in": "ms-settings:signinoptions",
    "printers": "ms-settings:printers",
    "printer": "ms-settings:printers",
    "about": "ms-settings:about",
    "game mode": "ms-settings:gaming-gamemode",
    "gaming": "ms-settings:gaming-gamebar",
}

_SETTINGS_RE = (
    re.compile(r"^(?:windows )?(?P<what>.+?) settings?(?: page)?$"),
    re.compile(r"^settings? (?:for |of |page for )?(?P<what>.+)$"),
)


def settings_page(text: str) -> Optional[str]:
    for pattern in _SETTINGS_RE:
        m = pattern.match(text)
        if m and m.group("what") in SETTINGS_PAGES:
            return SETTINGS_PAGES[m.group("what")]
    return SETTINGS_PAGES.get(text) if text in ("windows update",) else None


# ---- folders ------------------------------------------------------------------

#: Registry value under "User Shell Folders" for each folder people name. These
#: follow OneDrive redirection, which a guessed %USERPROFILE%\Documents does not.
_SHELL_FOLDERS = {
    "downloads": "{374DE290-123F-4565-9164-39C4925E467B}",
    "documents": "Personal",
    "desktop": "Desktop",
    "pictures": "My Pictures",
    "photos": "My Pictures",
    "videos": "My Video",
    "music": "My Music",
}
#: Opened as folders even without the word "folder". "photos", "music" and
#: "videos" are app names too ("open photos" is the Photos app), so they need it.
_BARE_FOLDER_NAMES = frozenset({"downloads", "documents", "desktop", "download"})


def known_folder(name: str) -> Optional[Path]:
    key = name.strip().lower()
    key = {"download": "downloads", "document": "documents", "picture": "pictures",
           "video": "videos"}.get(key, key)
    value = _SHELL_FOLDERS.get(key)
    if value is None:
        return None
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders",
        ) as k:
            path = Path(os.path.expandvars(winreg.QueryValueEx(k, value)[0]))
            if path.is_dir():
                return path
    except Exception:
        pass
    fallback = Path.home() / key.capitalize()
    return fallback if fallback.is_dir() else None


def _squash(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def search_roots() -> List[Path]:
    roots = [Path(r"C:\screate"), Path.home()]
    roots += [p for p in (known_folder(n) for n in ("desktop", "documents", "downloads")) if p]
    roots.append(Path("D:\\"))
    seen, out = set(), []
    for r in roots:
        if r.is_dir() and str(r).lower() not in seen:
            seen.add(str(r).lower())
            out.append(r)
    return out


def find_named_folder(name: str, roots: Optional[Iterable[Path]] = None, depth: int = 2) -> Optional[Path]:
    """A folder whose name matches `name`, ignoring case, spaces and dashes:
    "jarvis assistant" finds jarvis-assistant. Shallowest match wins."""
    wanted = _squash(name)
    if not wanted:
        return None
    frontier = list(roots if roots is not None else search_roots())
    for _ in range(depth):
        nxt = []
        for folder in frontier:
            try:
                entries = list(os.scandir(folder))
            except OSError:
                continue
            for e in entries:
                if not e.is_dir(follow_symlinks=False) or e.name.startswith((".", "$")):
                    continue
                if _squash(e.name) == wanted:
                    return Path(e.path)
                nxt.append(Path(e.path))
        frontier = nxt
    return None


def folder_for(text: str) -> Optional[Path]:
    """`text` names a folder: a known one, or "<name> folder" found on disk."""
    text = re.sub(r"^(?:the|my)\s+", "", text.strip().lower())
    named = re.match(r"^(?P<name>.+?) (?:folder|directory|dir)$", text)
    if named:
        base = named.group("name")
        return known_folder(base) or find_named_folder(base)
    if text in _BARE_FOLDER_NAMES:
        return known_folder(text)
    return None


# ---- the newest file of a kind ------------------------------------------------------

KINDS: Dict[str, Tuple[str, ...]] = {
    "pdf": (".pdf",),
    "document": (".pdf", ".docx", ".doc", ".txt", ".md"),
    "doc": (".docx", ".doc"),
    "word": (".docx", ".doc"),
    "excel": (".xlsx", ".xls", ".csv"),
    "sheet": (".xlsx", ".xls", ".csv"),
    "spreadsheet": (".xlsx", ".xls", ".csv"),
    "ppt": (".pptx", ".ppt"),
    "powerpoint": (".pptx", ".ppt"),
    "presentation": (".pptx", ".ppt"),
    "image": (".png", ".jpg", ".jpeg", ".webp", ".gif"),
    "photo": (".png", ".jpg", ".jpeg", ".webp", ".heic"),
    "picture": (".png", ".jpg", ".jpeg", ".webp"),
    "screenshot": (".png", ".jpg"),
    "video": (".mp4", ".mkv", ".mov", ".avi", ".webm"),
    "zip": (".zip", ".rar", ".7z"),
    "file": (),
    "download": (),
}

_LATEST_RE = re.compile(
    r"^(?:the |my )?(?:latest|newest|last|most recent|recent|last downloaded) "
    r"(?P<kind>[a-z]+?)s?(?: files?)?"
    r"(?: (?:in|from) (?:the |my )?(?P<folder>[a-z ]+?)(?: folder)?)?$"
)


def newest_file(folder: Path, extensions: Tuple[str, ...]) -> Optional[Path]:
    best: Optional[Tuple[float, Path]] = None
    try:
        for e in os.scandir(folder):
            if not e.is_file() or e.name.startswith(("~$", ".")):
                continue
            if e.name.lower().endswith((".crdownload", ".part", ".tmp")):
                continue  # still downloading
            if e.name.lower().endswith((".lnk", ".url", ".ini")):
                continue  # shortcuts and folder settings are not documents
            if extensions and not e.name.lower().endswith(extensions):
                continue
            mtime = e.stat().st_mtime
            if best is None or mtime > best[0]:
                best = (mtime, Path(e.path))
    except OSError:
        return None
    return best[1] if best else None


class NothingToOpen(Exception):
    """The request was understood, but what it names does not exist."""


# ---- the whole phrase -----------------------------------------------------------

_IN_APP_RE = re.compile(r"^(?P<target>.+?) (?:in|with|using) (?P<app>[a-z0-9 .+-]+)$")


def understand(text: str, app_target: Callable[[str], Optional[str]]) -> Optional[OpenRequest]:
    """`app_target(name)` resolves an app name to something launchable, or None."""
    text = " ".join((text or "").strip().lower().split())
    if not text:
        return None

    uri = settings_page(text)
    if uri:
        return OpenRequest("settings", uri, label=f"{uri.split(':', 1)[1] or 'Settings'} settings")

    latest = _LATEST_RE.match(text)
    if latest and latest.group("kind") in KINDS:
        place = latest.group("folder") or "downloads"
        folder = known_folder(place) or find_named_folder(place)
        if folder is None:
            raise NothingToOpen(f"I could not find a folder called {place!r}")
        kind = latest.group("kind")
        found = newest_file(folder, KINDS[kind])
        if found is None:
            raise NothingToOpen(f"there is no {kind} in {folder}")
        return OpenRequest("file", str(found), label=found.name)

    in_app = _IN_APP_RE.match(text)
    if in_app:
        app = app_target(in_app.group("app"))
        if app:
            raw = in_app.group("target")
            path = folder_for(raw) or folder_for(f"{raw} folder")
            if path is not None:
                return OpenRequest("in_app", str(path), app=app, label=f"{path.name} in {in_app.group('app')}")

    folder = folder_for(text)
    if folder is not None:
        return OpenRequest("folder", str(folder), label=folder.name)
    return None


# ---- "the Word file I just made" --------------------------------------------------

#: Where files people just made usually are: Office saves to Documents, browsers
#: to Downloads, and JARVIS's own documents go to Documents\JARVIS.
_RECENT_FOLDERS = ("documents", "desktop", "downloads")
_KIND_WORDS = re.compile(r"\b(" + "|".join(sorted(KINDS, key=len, reverse=True)) + r")s?\b")


_FILE_NAME = re.compile(r"[^\\/]+\.[A-Za-z0-9]{2,5}$")


def find_recent_file(description: str) -> Optional[Path]:
    """An existing path, a file named in the description, or the newest file
    of the kind the words describe - else None, never a guess.

    "the word file i just created" -> newest .docx in Documents, Desktop,
    Downloads (and Documents\\JARVIS). "report.docx" -> a file with exactly
    that name there. Words naming no kind of file ("send it") find nothing:
    this feeds a send, and sending the wrong file cannot be taken back.
    """
    text = (description or "").strip().strip('"')
    if text and Path(text).expanduser().is_file():
        return Path(text).expanduser()
    folders = [f for f in (known_folder(n) for n in _RECENT_FOLDERS) if f]
    docs = known_folder("documents")
    if docs and (docs / "JARVIS").is_dir():
        folders.append(docs / "JARVIS")

    named = _FILE_NAME.search(text)
    if named:
        wanted = named.group(0).lower()
        for folder in folders:
            candidate = next((p for p in folder.iterdir() if p.name.lower() == wanted), None) \
                if folder.is_dir() else None
            if candidate is not None and candidate.is_file():
                return candidate
        return None

    found = _KIND_WORDS.search(text.lower())
    if not found:
        return None
    extensions = KINDS[found.group(1)]
    best: Optional[Tuple[float, Path]] = None
    for folder in folders:
        newest = newest_file(folder, extensions)
        if newest is not None:
            mtime = newest.stat().st_mtime
            if best is None or mtime > best[0]:
                best = (mtime, newest)
    return best[1] if best else None
