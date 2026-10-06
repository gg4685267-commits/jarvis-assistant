"""whatsapp_desktop_send never presses Enter on a chat it cannot confirm.

On 2026-09-11 a message meant for Gautam landed in his mother's chat. The
window title is always "WhatsApp", so it cannot say which chat is open; the
tool now requires the focused message box to hold exactly our text (put there
only by the deep link to the right number) before it presses Enter, and the
box to be empty afterwards before it reports "Sent".
"""

import asyncio
from types import SimpleNamespace

from jarvis.tools.base import ToolContext
from jarvis.tools.whatsapp_desktop import WhatsAppDesktopSendTool, phone_digits


class People:
    def __init__(self, phone="+91 98123 45678"):
        self.phone = phone

    def resolve(self, name):
        person = SimpleNamespace(canonical_name="Mata Sri", phone=self.phone)
        return SimpleNamespace(resolved=True, person=person, question=lambda: "")


def make(box_before, box_after=None, title="WhatsApp", phone="+91 98123 45678"):
    state = {"box": None, "enters": 0, "opened": []}

    def opener(url):
        state["opened"].append(url)
        state["box"] = box_before

    def enter():
        state["enters"] += 1
        state["box"] = box_after

    tool = WhatsAppDesktopSendTool(
        people=People(phone), opener=opener, title=lambda: title, enter=enter,
        compose=lambda: state["box"], wait_s=0.3, poll_s=0.01, confirm_s=0.1,
    )
    return tool, state


def send(tool, message="I'll be late"):
    return asyncio.run(tool.run({"recipient": "maa", "message": message}, ToolContext()))


def test_sends_when_our_text_is_in_the_box_and_clears():
    tool, state = make(box_before="I'll be late", box_after="")
    result = send(tool)
    assert result.ok and state["enters"] == 1
    assert result.output["confirmed"] is True
    assert "phone=919812345678" in state["opened"][0]


def test_wrong_chat_is_never_sent_to():
    # The link failed to switch chats; the focused box holds an old draft.
    tool, state = make(box_before="draft to someone else")
    result = send(tool)
    assert not result.ok and state["enters"] == 0
    assert "did NOT press send" in result.error


def test_unreadable_box_is_never_sent_to():
    tool, state = make(box_before=None)
    assert not send(tool).ok and state["enters"] == 0


def test_whatsapp_not_in_front_is_never_sent_to():
    tool, state = make(box_before="I'll be late", title="Windows PowerShell")
    assert not send(tool).ok and state["enters"] == 0


def test_text_still_in_box_after_enter_is_not_reported_as_sent():
    tool, state = make(box_before="I'll be late", box_after="I'll be late")
    result = send(tool)
    assert not result.ok and state["enters"] == 1
    assert "may NOT have gone" in result.error


def test_no_number_no_send():
    tool, state = make(box_before="I'll be late", phone="")
    result = send(tool)
    assert not result.ok and state["opened"] == [] and state["enters"] == 0


def test_whitespace_and_case_do_not_block_a_real_match():
    tool, state = make(box_before="i'll  be LATE\n", box_after="")
    assert send(tool).ok


def test_ten_digit_indian_number_gets_country_code():
    assert phone_digits("98123 45678") == "919812345678"
