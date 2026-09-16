"""App-skill lifecycle: the shared shape every application skill follows.

`tools/apps` knows how to click things on one page of one site. This package
is one level up: the same ten-phase arc - discover the app, open it,
authenticate, read, search, draft, prepare, confirm, send, verify - shows up
for Gmail, for a calendar, for a shopping site, for anything JARVIS is asked
to operate on someone's behalf. Writing that arc once means a new app is a new
`AppSkill` subclass, not a new copy of the confirmation logic.

`gmail.py` is the one app taken all the way through the arc against an
injected backend, so the abstraction is proven before anything else is built
on it. `email_policy.py` is the judgment layer on top - which mail matters,
what a thread is about, when a reply may go out unattended - kept separate
from the mechanics of driving Gmail itself.
"""

from __future__ import annotations
