"""§13, §14: reading the shade without becoming the thing that gets muted.

Three judgements are being tested, and each has a specific way of going wrong:
reading a group's name as a person, announcing the same message on every
poll, and promoting an advert to IMPORTANT because it came from a number in
the contact book.
"""

from __future__ import annotations

import pytest

from fake_phone import (
    FakeNotification,
    incoming_call,
    missed_call,
    whatsapp_group,
    whatsapp_message,
)
from jarvis.graph.people import Person, PersonRegistry
from jarvis.interaction.events import EventKind
from jarvis.notifications.classifier import (
    BURST_THRESHOLD,
    Mode,
    NotificationClassifier,
    Priority,
    at_least,
)
from jarvis.notifications.dedup import Deduplicator, fingerprint
from jarvis.notifications.parser import Category, parse
from jarvis.notifications.pipeline import NotificationPipeline


@pytest.fixture
def people():
    registry = PersonRegistry()
    registry.register(
        Person(id="rahul", canonical_name="Rahul Sharma", aliases=("rahul",))
    )
    return registry


# ---- parsing (§13) ---------------------------------------------------------


def test_a_private_message_names_the_sender_in_the_title():
    note = parse(whatsapp_message("Rahul Sharma", "are you free"))
    assert note.category is Category.MESSAGE
    assert note.sender == "Rahul Sharma"
    assert note.conversation == "Rahul Sharma"
    assert note.is_group is False
    assert note.confidence >= 0.9


def test_a_group_message_names_the_group_in_the_title_and_the_sender_in_the_body():
    """Reading the title as the sender would put a group in the contact slots.

    "Call that person" would then try to dial a group, which is the concrete
    failure this parse exists to prevent.
    """
    note = parse(whatsapp_group("Family Group", "Rahul", "on my way"))
    assert note.category is Category.GROUP_MESSAGE
    assert note.is_group is True
    assert note.conversation == "Family Group"
    assert note.sender == "Rahul"
    # Weaker than a private message: he spoke to a room, not to the user.
    assert note.confidence < 0.9


def test_an_app_talking_about_itself_names_nobody():
    note = parse(FakeNotification("com.whatsapp", "WhatsApp", "2 new messages"))
    assert note.sender is None
    assert note.confidence == 0.0


@pytest.mark.parametrize(
    "text,category",
    [
        ("Incoming voice call", Category.INCOMING_CALL),
        ("Missed voice call", Category.MISSED_CALL),
        ("Ongoing call", Category.ONGOING_CALL),
        ("Tap to return to call", Category.ONGOING_CALL),
    ],
)
def test_calls_are_told_apart_from_messages(text, category):
    assert parse(FakeNotification("com.whatsapp", "Rahul", text)).category is category


def test_the_word_call_in_an_ordinary_message_is_not_a_call():
    """Matching on the presence of "call" would misread half a conversation."""
    note = parse(whatsapp_message("Rahul Sharma", "give me a call when you can"))
    assert note.category is Category.MESSAGE
    assert note.is_call is False


@pytest.mark.parametrize(
    "text",
    ["3 new messages", "5 messages from 2 chats", "Checking for new messages"],
)
def test_summary_and_service_notifications_name_nobody(text):
    note = parse(FakeNotification("com.whatsapp", "WhatsApp", text))
    assert note.names_a_person is False


def test_a_non_messaging_app_never_contributes_a_contact():
    """An advert naming "Your order" must not become someone JARVIS can call."""
    note = parse(FakeNotification("com.shopping.app", "Your order", "is on its way"))
    assert note.sender is None
    assert note.category is Category.OTHER


def test_the_body_is_not_kept_by_default():
    note = parse(whatsapp_message("Rahul Sharma", "meet me at the usual place"))
    assert note.redacted is True
    assert "usual place" not in (note.preview or "")


def test_a_preview_is_kept_when_explicitly_allowed():
    note = parse(whatsapp_message("Rahul Sharma", "on my way"), allow_preview=True)
    assert note.redacted is False
    assert note.preview == "on my way"


def test_a_call_notification_is_the_most_certain_observation_the_phone_offers():
    note = parse(incoming_call("Rahul Sharma"))
    assert note.confidence >= 0.97


# ---- deduplication (§13) ---------------------------------------------------


def test_the_same_notification_read_twice_is_suppressed():
    """`dumpsys` re-reports the shade every sweep. This is the whole reason."""
    dedup = Deduplicator()
    note = parse(whatsapp_message("Rahul Sharma", "hey"))

    assert dedup.check(note).fresh is True
    for _ in range(5):
        assert dedup.check(note).fresh is False
    assert dedup.suppressed == 5


def test_an_updated_notification_passes_because_it_is_new_information():
    """WhatsApp rewrites one notification in place as messages arrive.

    Keying on identity alone would swallow every follow-up message in a
    conversation - the second message would never be mentioned.
    """
    dedup = Deduplicator()
    key = "0|com.whatsapp|1|null|10123"
    first = parse(whatsapp_message("Rahul Sharma", "hey", key=key))
    second = parse(whatsapp_message("Rahul Sharma", "hey / are you free", key=key))

    assert dedup.check(first).fresh is True
    assert dedup.check(second).fresh is True


def test_a_burst_from_one_conversation_is_counted_not_repeated():
    dedup = Deduplicator()
    verdicts = [
        dedup.check(parse(whatsapp_message("Rahul Sharma", f"line {i}")))
        for i in range(4)
    ]
    assert all(v.fresh for v in verdicts)
    assert verdicts[-1].burst_size == 4
    assert verdicts[-1].is_burst


def test_a_burst_is_per_conversation():
    dedup = Deduplicator()
    dedup.check(parse(whatsapp_message("Rahul Sharma", "a")))
    verdict = dedup.check(parse(whatsapp_message("Aman Verma", "b")))
    assert verdict.burst_size == 1


def test_an_entry_is_forgotten_once_it_ages_out():
    clock = [1000.0]
    dedup = Deduplicator(ttl=60, clock=lambda: clock[0])
    note = parse(whatsapp_message("Rahul Sharma", "hey"))

    assert dedup.check(note).fresh is True
    clock[0] += 120
    assert dedup.check(note).fresh is True


def test_forget_makes_one_notification_announceable_again():
    dedup = Deduplicator()
    note = parse(whatsapp_message("Rahul Sharma", "hey"))
    dedup.check(note)
    assert dedup.forget(note) is True
    assert dedup.check(note).fresh is True


def test_the_fingerprint_covers_the_body():
    a = parse(whatsapp_message("Rahul Sharma", "hey"))
    b = parse(whatsapp_message("Rahul Sharma", "different"))
    assert fingerprint(a) != fingerprint(b)


def test_the_dedup_table_stays_bounded():
    dedup = Deduplicator()
    for i in range(3500):
        dedup.check(parse(whatsapp_message(f"Person {i}", f"body {i}")))
    assert len(dedup._seen) <= 3000


# ---- classification (§14) --------------------------------------------------


def test_an_incoming_call_is_urgent_whoever_it_is_from():
    """It expires in fifteen seconds. Nothing else has that property."""
    classifier = NotificationClassifier()
    verdict = classifier.classify(parse(incoming_call("Unknown Number")))
    assert verdict.priority is Priority.URGENT


def test_a_missed_call_is_important():
    classifier = NotificationClassifier()
    assert classifier.classify(parse(missed_call("Rahul"))).priority is Priority.IMPORTANT


def test_an_ordinary_message_is_normal():
    classifier = NotificationClassifier()
    verdict = classifier.classify(parse(whatsapp_message("Someone", "hi")))
    assert verdict.priority is Priority.NORMAL


def test_a_repeat_from_a_known_contact_is_important(people):
    """§14's "repeated message from important contact"."""
    classifier = NotificationClassifier(people=people)
    classifier.classify(parse(whatsapp_message("Rahul Sharma", "one")))
    verdict = classifier.classify(parse(whatsapp_message("Rahul Sharma", "two")))

    assert verdict.priority is Priority.IMPORTANT
    assert verdict.known_contact is True


def test_a_burst_from_a_stranger_is_still_important():
    classifier = NotificationClassifier()
    for i in range(BURST_THRESHOLD):
        verdict = classifier.classify(parse(whatsapp_message("Stranger", f"m{i}")))
    assert verdict.priority is Priority.IMPORTANT


@pytest.mark.parametrize(
    "text",
    [
        "50% off everything, hurry!",
        "Reply STOP to stop",
        "You have won a prize, claim your reward",
        "Check out bit.ly/xyz for a limited time offer",
        "Pre-approved loan offer just for you",
    ],
)
def test_marketing_shape_is_recognised_the_first_time(text):
    """Matching on shape rather than sender catches a new spammer on day one."""
    classifier = NotificationClassifier()
    verdict = classifier.classify(parse(FakeNotification("com.whatsapp", "Offers", text)))
    assert verdict.priority is Priority.SPAM_LIKE


def test_marketing_from_a_known_contact_is_still_marketing(people):
    """Shape is checked before "who", deliberately."""
    classifier = NotificationClassifier(people=people)
    verdict = classifier.classify(
        parse(whatsapp_message("Rahul Sharma", "50% off everything, hurry!"))
    )
    assert verdict.priority is Priority.SPAM_LIKE


@pytest.mark.parametrize(
    "text", ["Update available - install now", "Backup completed", "Rate this app"]
)
def test_housekeeping_is_low_priority(text):
    classifier = NotificationClassifier()
    verdict = classifier.classify(parse(FakeNotification("com.android.vending", "Play", text)))
    assert verdict.priority is Priority.LOW_PRIORITY


def test_a_group_message_is_low_priority_by_default():
    classifier = NotificationClassifier()
    verdict = classifier.classify(parse(whatsapp_group("Class Group", "Someone", "hi")))
    assert verdict.priority is Priority.LOW_PRIORITY


def test_a_contact_marked_important_outranks_the_default():
    classifier = NotificationClassifier(important_contacts=["Mata Sri"])
    verdict = classifier.classify(parse(whatsapp_message("Mata Sri", "call me")))
    assert verdict.priority is Priority.IMPORTANT


# ---- delivery modes (§14) --------------------------------------------------


@pytest.mark.parametrize(
    "mode,priority,expected",
    [
        (Mode.OFF, Priority.URGENT, False),
        (Mode.ALL, Priority.SPAM_LIKE, True),
        (Mode.URGENT_ONLY, Priority.IMPORTANT, False),
        (Mode.URGENT_ONLY, Priority.URGENT, True),
        (Mode.IMPORTANT_ONLY, Priority.NORMAL, False),
        (Mode.IMPORTANT_ONLY, Priority.IMPORTANT, True),
    ],
)
def test_each_mode_lets_through_what_it_says(mode, priority, expected):
    from jarvis.notifications.classifier import Classification

    classifier = NotificationClassifier(mode=mode)
    note = parse(whatsapp_message("Someone", "hi"))
    verdict = Classification(priority)
    assert classifier.should_announce(note, verdict) is expected


def test_smart_mode_is_not_a_floor(people):
    """It passes an ordinary message from a known contact and blocks the
    identical one from a stranger. A priority floor cannot express that."""
    classifier = NotificationClassifier(people=people, mode=Mode.SMART)

    known = parse(whatsapp_message("Rahul Sharma", "hi"))
    stranger = parse(whatsapp_message("Unknown Number", "hi"))

    assert classifier.should_announce(known, classifier.classify(known)) is True
    assert classifier.should_announce(stranger, classifier.classify(stranger)) is False


def test_priority_ordering_is_explicit():
    assert at_least(Priority.URGENT, Priority.IMPORTANT)
    assert not at_least(Priority.NORMAL, Priority.IMPORTANT)


# ---- the pipeline ----------------------------------------------------------


def test_the_pipeline_produces_an_interaction_event(people):
    pipeline = NotificationPipeline(people=people)
    event = pipeline.ingest(whatsapp_message("Rahul Sharma", "hey"), device="phone")

    assert event is not None
    assert event.kind is EventKind.MESSAGE_RECEIVED
    assert event.entity == "Rahul Sharma"
    assert event.source.value == "whatsapp"
    assert event.meta["priority"] == "normal"


def test_a_missed_call_notification_becomes_a_missed_call_event():
    """It must reach `last_missed_call`, not the generic notification slot."""
    pipeline = NotificationPipeline()
    event = pipeline.ingest(missed_call("Rahul Sharma"))
    assert event.kind is EventKind.CALL_MISSED


def test_a_duplicate_produces_no_second_event():
    pipeline = NotificationPipeline()
    note = whatsapp_message("Rahul Sharma", "hey")
    assert pipeline.ingest(note) is not None
    assert pipeline.ingest(note) is None


def test_deduplication_happens_before_classification():
    """Otherwise a re-read notification manufactures a burst out of one message.

    The priority of a message would then depend on how often the pump ran,
    which is the kind of bug that only shows up on a slow machine.
    """
    pipeline = NotificationPipeline()
    note = whatsapp_message("Rahul Sharma", "hey")
    for _ in range(6):
        pipeline.ingest(note)

    announcements = pipeline.recent()
    assert len(announcements) == 1
    assert announcements[0].priority is Priority.NORMAL


def test_a_service_notification_is_recorded_as_nothing():
    """Recording it would displace a real message from the notification slot."""
    pipeline = NotificationPipeline()
    assert pipeline.ingest(
        FakeNotification("com.whatsapp", "WhatsApp", "Checking for new messages")
    ) is None


def test_the_announcement_callback_fires_only_for_what_the_mode_allows():
    spoken = []
    pipeline = NotificationPipeline(mode=Mode.URGENT_ONLY, on_announce=spoken.append)

    pipeline.ingest(whatsapp_message("Someone", "hi"))
    assert spoken == []

    pipeline.ingest(incoming_call("Rahul Sharma"))
    assert len(spoken) == 1
    assert spoken[0].text == "Boss, Rahul Sharma is calling."


@pytest.mark.parametrize(
    "note,expected",
    [
        (whatsapp_message("Rahul Sharma", "hi"), "Boss, Rahul Sharma sent you a WhatsApp message."),
        (incoming_call("Rahul Sharma"), "Boss, Rahul Sharma is calling."),
        (missed_call("Rahul Sharma"), "Boss, you missed a call from Rahul Sharma."),
    ],
)
def test_the_spoken_line_matches_the_brief(note, expected):
    """§32's wording, checked literally."""
    pipeline = NotificationPipeline(mode=Mode.ALL)
    pipeline.ingest(note)
    assert pipeline.recent()[0].text == expected


def test_a_burst_is_announced_once_with_a_count():
    """"Rahul sent six messages", not "Rahul sent a message" six times."""
    pipeline = NotificationPipeline(mode=Mode.ALL)
    for i in range(4):
        pipeline.ingest(whatsapp_message("Rahul Sharma", f"line {i}"))

    assert pipeline.recent()[0].text == "Boss, Rahul Sharma sent you 4 WhatsApp messages."


def test_an_important_message_offers_to_read_itself(people):
    pipeline = NotificationPipeline(people=people, mode=Mode.SMART)
    pipeline.ingest(whatsapp_message("Rahul Sharma", "one"))
    pipeline.ingest(whatsapp_message("Rahul Sharma", "two"))

    latest = pipeline.recent()[0]
    assert latest.priority is Priority.IMPORTANT
    assert latest.offer_to_read is True


def test_the_pipeline_snapshot_reports_its_own_work():
    pipeline = NotificationPipeline()
    pipeline.ingest(whatsapp_message("Rahul Sharma", "hey"))
    snapshot = pipeline.snapshot()

    assert snapshot["ingested"] == 1
    assert snapshot["dedup"]["passed"] == 1
    assert snapshot["classifier"]["mode"] == "smart"
