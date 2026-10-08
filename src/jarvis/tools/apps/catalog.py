"""What JARVIS knows about each application.

A generic browser tool can reach any site; it cannot know that LinkedIn's feed
lives behind `/feed/` or that WhatsApp shows a QR code when the session has
lapsed. This is that knowledge, kept as data so adding an app is a table entry
rather than a new tool.

Selectors on these sites change without notice, so nothing here depends on a
single brittle path. Each app lists several candidates and the tools try them in
order; when none match, the tool says the page was not recognised instead of
clicking something arbitrary. Guessing on someone's real account is worse than
stopping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class WebApp:
    """One site JARVIS can work, and how to recognise its parts."""

    name: str
    home: str
    #: Where each named surface lives. "feed", "messages", "notifications".
    surfaces: Dict[str, str] = field(default_factory=dict)
    #: Text or selectors that only appear when signed OUT. Weaker than the URL
    #: signal below: wording changes by locale and A/B test.
    signed_out: tuple = ()
    #: URL fragments that mean "you were bounced to a login wall". Asking for
    #: /feed/ and landing on /login/ is unambiguous in a way page text is not.
    signed_out_urls: tuple = ("/login", "/signup", "i/flow/login", "accounts/login")
    #: Selector candidates, tried in order, for the composer and its send button.
    composer: tuple = ()
    send_button: tuple = ()
    search_box: tuple = ()
    #: Where readable content lives, for "what does my feed say".
    content: tuple = ()
    #: Whether posting here is public. Drives which permission gate applies.
    publishes_publicly: bool = True
    notes: str = ""

    def url_for(self, surface: Optional[str] = None) -> str:
        if not surface:
            return self.home
        return self.surfaces.get(surface.lower(), self.home)


#: The applications JARVIS knows. Extending this is a data change.
APPS: Dict[str, WebApp] = {
    "linkedin": WebApp(
        name="LinkedIn",
        home="https://www.linkedin.com/feed/",
        surfaces={
            "feed": "https://www.linkedin.com/feed/",
            "messages": "https://www.linkedin.com/messaging/",
            "notifications": "https://www.linkedin.com/notifications/",
            "jobs": "https://www.linkedin.com/jobs/",
            "profile": "https://www.linkedin.com/in/me/",
        },
        signed_out=("Join now", "New to LinkedIn?", "input#session_key"),
        composer=(
            "button.share-box-feed-entry__trigger",
            "div.ql-editor[contenteditable='true']",
            "[aria-label='Text editor for creating content']",
        ),
        send_button=("button.share-actions__primary-action", "button:has-text('Post')"),
        search_box=("input.search-global-typeahead__input", "[aria-label='Search']"),
        content=("main", "div.scaffold-finite-scroll__content", "div.feed-shared-update-v2"),
        notes="Professional network; posts are public to your connections.",
    ),
    "x": WebApp(
        name="X (Twitter)",
        home="https://x.com/home",
        surfaces={
            "feed": "https://x.com/home",
            "home": "https://x.com/home",
            "messages": "https://x.com/messages",
            "notifications": "https://x.com/notifications",
            "profile": "https://x.com/settings/profile",
        },
        signed_out=(
            "Happening now", "Continue with Google", "Continue with Apple",
            "Email or username", "[data-testid='loginButton']",
        ),
        # x.com/home bounces to the bare domain when signed out.
        signed_out_urls=("i/flow/login", "/login", "://x.com/$", "://twitter.com/$"),
        composer=(
            "[data-testid='tweetTextarea_0']",
            "div.public-DraftEditor-content[contenteditable='true']",
        ),
        send_button=("[data-testid='tweetButtonInline']", "[data-testid='tweetButton']"),
        search_box=("[data-testid='SearchBox_Search_Input']",),
        content=("[data-testid='primaryColumn']", "article[data-testid='tweet']"),
        notes=(
            "Automation is against X's terms and is actively detected; "
            "posting programmatically risks the account."
        ),
    ),
    "instagram": WebApp(
        name="Instagram",
        home="https://www.instagram.com/",
        surfaces={
            "feed": "https://www.instagram.com/",
            "messages": "https://www.instagram.com/direct/inbox/",
            "notifications": "https://www.instagram.com/notifications/",
            "explore": "https://www.instagram.com/explore/",
        },
        signed_out=("input[name='username']", "Forgot password?"),
        signed_out_urls=("accounts/login", "accounts/signup"),
        composer=("textarea[aria-label='Write a caption...']", "div[role='textbox']"),
        send_button=("div[role='button']:has-text('Share')", "button:has-text('Post')"),
        search_box=("input[aria-label='Search input']",),
        content=("main[role='main']", "article"),
        notes=(
            "Instagram detects automation aggressively and the web composer "
            "does not support image upload without a file dialog; treat as "
            "read-and-draft rather than post."
        ),
    ),
    "whatsapp": WebApp(
        name="WhatsApp Web",
        home="https://web.whatsapp.com/",
        surfaces={
            "messages": "https://web.whatsapp.com/",
            "chats": "https://web.whatsapp.com/",
        },
        signed_out=("Log into WhatsApp Web", "Scan this QR code", "canvas[aria-label*='Scan']"),
        composer=(
            "div[contenteditable='true'][data-tab='10']",
            "footer div[contenteditable='true']",
        ),
        send_button=("button[aria-label='Send']", "span[data-icon='send']"),
        search_box=("div[contenteditable='true'][data-tab='3']",),
        content=("#main", "div[role='application']"),
        publishes_publicly=False,
        notes=(
            "Messages are private but irreversible once sent. Requires the "
            "phone to have paired this browser via QR at least once."
        ),
    ),
    "gmail": WebApp(
        name="Gmail",
        home="https://mail.google.com/mail/u/0/#inbox",
        surfaces={
            "inbox": "https://mail.google.com/mail/u/0/#inbox",
            "messages": "https://mail.google.com/mail/u/0/#inbox",
            "sent": "https://mail.google.com/mail/u/0/#sent",
        },
        signed_out=("Sign in", "input[type='email']"),
        composer=("div[aria-label='Message Body']",),
        send_button=("div[role='button'][data-tooltip*='Send']",),
        search_box=("input[aria-label='Search mail']",),
        content=("div[role='main']",),
        publishes_publicly=False,
        notes="Email is irreversible once sent.",
    ),
    "youtube": WebApp(
        name="YouTube",
        home="https://www.youtube.com/",
        surfaces={
            "feed": "https://www.youtube.com/",
            "subscriptions": "https://www.youtube.com/feed/subscriptions",
            "history": "https://www.youtube.com/feed/history",
        },
        signed_out=("Sign in",),
        search_box=("input#search", "[name='search_query']"),
        content=("#contents", "ytd-app"),
        notes="Read-only in practice; commenting is a public action.",
    ),
    "github": WebApp(
        name="GitHub",
        home="https://github.com/",
        surfaces={
            "feed": "https://github.com/",
            "notifications": "https://github.com/notifications",
            "issues": "https://github.com/issues",
            "pulls": "https://github.com/pulls",
        },
        signed_out=("Sign in", "input#login_field"),
        composer=("textarea#new_comment_field", "textarea[name='comment[body]']"),
        send_button=("button:has-text('Comment')",),
        search_box=("input[name='q']", "[data-target='qbsearch-input.inputButtonText']"),
        content=("main",),
        notes="Comments and issues are public.",
    ),
    # Google's apps (his priority group, 2026-10-08): pages to open, nothing
    # more yet - so no composer or send selectors.
    "google calendar": WebApp(
        name="Google Calendar",
        home="https://calendar.google.com/calendar/u/0/r",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google drive": WebApp(
        name="Google Drive",
        home="https://drive.google.com/drive/my-drive",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google docs": WebApp(
        name="Google Docs",
        home="https://docs.google.com/document/u/0/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google sheets": WebApp(
        name="Google Sheets",
        home="https://docs.google.com/spreadsheets/u/0/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google slides": WebApp(
        name="Google Slides",
        home="https://docs.google.com/presentation/u/0/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google meet": WebApp(
        name="Google Meet",
        home="https://meet.google.com/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google maps": WebApp(
        name="Google Maps",
        home="https://www.google.com/maps",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google classroom": WebApp(
        name="Google Classroom",
        home="https://classroom.google.com/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "google keep": WebApp(
        name="Google Keep",
        home="https://keep.google.com/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
    "youtube music": WebApp(
        name="YouTube Music",
        home="https://music.youtube.com/",
        signed_out=("Sign in",),
        publishes_publicly=False,
    ),
}

#: Spoken names people actually use, mapped to catalogue keys.
ALIASES: Dict[str, str] = {
    "twitter": "x", "tweet": "x", "tweets": "x",
    "insta": "instagram", "ig": "instagram",
    "wa": "whatsapp", "whats app": "whatsapp", "whatsapp web": "whatsapp",
    "linked in": "linkedin", "li": "linkedin",
    "mail": "gmail", "email": "gmail", "google mail": "gmail",
    "yt": "youtube",
    "gh": "github",
    "gcal": "google calendar", "calendar": "google calendar",
    "gdrive": "google drive", "drive": "google drive", "my drive": "google drive",
    "google doc": "google docs", "docs": "google docs",
    "google sheet": "google sheets", "sheets": "google sheets",
    "meet": "google meet", "maps": "google maps", "google map": "google maps",
    "classroom": "google classroom", "keep": "google keep",
    "yt music": "youtube music",
}


def resolve(name: str) -> Optional[WebApp]:
    """Find an app by name or the way someone would say it."""
    key = " ".join(str(name or "").lower().split())
    if not key:
        return None
    key = ALIASES.get(key, key)
    if key in APPS:
        return APPS[key]
    # Tolerate "open my linkedin feed" style phrasing.
    return next((app for alias, app in APPS.items() if alias in key), None)


def known() -> List[str]:
    return sorted(APPS)
