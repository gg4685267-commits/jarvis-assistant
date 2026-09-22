"""The contact book the identity layer resolves against.

`PersonRegistry` resolves a name to a person; it does not remember one
across restarts. The knowledge graph persists *edges* - who you know, where
they work, how they can be reached - but an alias is not an edge. "mummy"
is not a fact about a person, it is how one particular operator addresses
her, and a graph that stored it as world-knowledge would be asserting
something true only inside one house.

So aliases need their own store, and this is it: one JSON file, readable
and hand-editable, loaded at startup. A missing file means an empty book,
not an error - a fresh install has no contacts and must still start.

Nothing here decides *whether* to send anything. `send_message` stays
`always_confirm`, `RiskLevel.HIGH`, and can never reach the DIRECT tier;
resolving a name only means the confirmation can finally name a person
instead of describing a message and hoping the right chat is focused.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from .knowledge import KnowledgeGraph
from .people import Person, PersonRegistry

logger = logging.getLogger(__name__)

#: Where the book lives, relative to the project root.
DEFAULT_PATH = Path("config") / "contacts.json"


def _tuple_of_strings(value: Any) -> tuple:
    """Coerce a JSON field to a tuple of non-empty strings."""
    if not value:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, Sequence):
        return ()
    return tuple(str(v).strip() for v in value if str(v).strip())


def person_from_dict(record: Dict[str, Any]) -> Person:
    """Build one `Person` from one JSON record.

    Raises `ValueError` on a record with no usable name, because a contact
    that cannot be addressed is not a contact - and silently dropping the
    name while keeping the aliases would produce an entry that answers to
    "mummy" and resolves to nobody.
    """
    name = str(record.get("name") or record.get("canonical_name") or "").strip()
    if not name:
        raise ValueError("contact has no 'name'")

    identifier = str(record.get("id") or "").strip() or name.lower().replace(" ", "-")

    return Person(
        id=identifier,
        canonical_name=name,
        aliases=_tuple_of_strings(record.get("aliases")),
        relationship=str(record.get("relationship") or "").strip(),
        organizations=_tuple_of_strings(record.get("organizations")),
        projects=_tuple_of_strings(record.get("projects")),
        channels=_tuple_of_strings(record.get("channels")),
        source=str(record.get("source") or "contacts.json"),
        phone=str(record.get("phone") or record.get("number") or "").strip(),
    )


def load_contacts(
    project_root: Optional[Union[str, Path]] = None,
    *,
    path: Optional[Union[str, Path]] = None,
    graph: Optional[KnowledgeGraph] = None,
) -> PersonRegistry:
    """Load the contact book, or return an empty registry.

    Deliberately total: a missing file, unreadable file, malformed JSON or
    malformed record never raises and never stops startup. The assistant
    booting without contacts is a degraded assistant; the assistant refusing
    to boot because one comma is wrong is a broken one.

    One bad record is skipped on its own rather than discarding the file -
    a typo in the ninth contact should not silently unregister the other
    eight, which is exactly the failure that gets a message sent to the
    wrong chat.
    """
    registry = PersonRegistry(graph)

    book = Path(path) if path is not None else Path(project_root or Path.cwd()) / DEFAULT_PATH
    if not book.exists():
        logger.debug("no contact book at %s", book)
        return registry

    try:
        raw = json.loads(book.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        logger.warning("could not read contact book %s: %s", book, e)
        return registry

    records = raw.get("contacts") if isinstance(raw, dict) else raw
    if not isinstance(records, list):
        logger.warning("contact book %s has no 'contacts' list", book)
        return registry

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            logger.warning("contact %d in %s is not an object - skipped", index, book)
            continue
        try:
            person = person_from_dict(record)
        except (ValueError, TypeError) as e:
            logger.warning("contact %d in %s skipped: %s", index, book, e)
            continue
        registry.register(person, evidence=f"{book.name}: {person.id}")

    logger.info("loaded %d contact(s) from %s", len(registry), book)
    return registry


#: How many tokens a recipient may span. Four covers "mata shri", "rahul
#: sharma", "dr anita rao" and the long-form family address; beyond that the
#: cost is more candidate lookups on the hot path for names nobody uses.
MAX_RECIPIENT_TOKENS = 4


def resplit_recipient(
    registry: PersonRegistry, person: str, message: str
) -> Optional[tuple]:
    """Grow a one-token recipient into the body while a *registered* alias matches.

    The classifier takes a single token as the recipient, because a regex
    cannot tell a surname from the first word of a sentence. A contact book
    can: "mata shri" is a name here and "shri hello" is not a message.

    So the split is re-decided against the book, longest match winning, and
    only against aliases that are actually registered - this can correct a
    recipient, never invent one. Returns `(recipient, remaining_body)`, or
    None when no candidate resolves at all.

    The cost is at most `MAX_RECIPIENT_TOKENS` dict lookups, microseconds, so
    it stays on the fast path rather than becoming a reason to call a model.

    Getting this wrong has a specific, ugly failure: leaving "mata shri
    hello" split as person="mata" and body="shri hello" drafts a message to
    the right person whose text begins with her own name.
    """
    tokens = message.split()
    limit = min(MAX_RECIPIENT_TOKENS - 1, len(tokens))

    best: Optional[tuple] = None
    for take in range(limit + 1):
        candidate = " ".join([person] + tokens[:take])
        if registry.resolve(candidate).resolved:
            best = (candidate, " ".join(tokens[take:]))
    return best
