"""Model-written code executing on the machine is the most dangerous capability
in this project, so most of this file is attacks.

The structure mirrors the defence: what the analyser understands, what the
policy refuses, what the interpreter blocks even if the policy were wrong, and
what still runs once all three are satisfied. A test that only checks the happy
path would be testing that the feature exists, not that it is safe.
"""

from __future__ import annotations

import pytest

from jarvis.codeact import (
    ALWAYS_CONFIRM,
    NEVER_AUTOMATIC,
    Capability,
    CodeSandbox,
    Decision,
    PolicyBridge,
    analyse,
)


@pytest.fixture
def clicks():
    return []


@pytest.fixture
def box(clicks):
    return CodeSandbox(
        tools={
            "click": lambda target: clicks.append(target) or f"clicked {target}",
            "read_file": lambda p: f"contents of {p}",
        }
    )


# ---------------------------------------------------------------------------
# static analysis
# ---------------------------------------------------------------------------


def test_pure_arithmetic_has_no_capabilities():
    p = analyse("x = 2 + 2\ny = [i*i for i in range(5)]\nsum(y)")
    assert p.pure
    assert not p.needs_human and not p.refusable


@pytest.mark.parametrize(
    "code,capability",
    [
        ("import os", Capability.SUBPROCESS),
        ("import subprocess", Capability.SUBPROCESS),
        ("import socket", Capability.NETWORK),
        ("import requests", Capability.NETWORK),
        ("import shutil", Capability.FILE_DELETE),
        ("import pyautogui", Capability.DESKTOP_INPUT),
        ("import ctypes", Capability.SUBPROCESS),
    ],
)
def test_imports_are_classified(code, capability):
    assert capability in analyse(code).capabilities


def test_open_for_reading_and_writing_are_different_capabilities():
    assert Capability.FILE_READ in analyse('open("f")').capabilities
    assert Capability.FILE_WRITE in analyse('open("f", "w")').capabilities
    assert Capability.FILE_WRITE in analyse('open("f", mode="a")').capabilities


def test_a_delete_is_a_delete_whatever_the_receiver_is_called():
    """`x.unlink()` is a delete no matter what x was named."""
    assert Capability.FILE_DELETE in analyse("anything.unlink()").capabilities
    assert Capability.FILE_DELETE in analyse("q.rmtree('/')").capabilities


def test_dunder_traversal_is_recorded_as_an_escape():
    p = analyse("().__class__.__bases__[0].__subclasses__()")
    assert p.escapes
    assert p.refusable


def test_dynamic_evaluation_is_classified():
    for code in ('eval("1")', 'exec("x=1")', '__import__("os")', 'getattr(o, "x")'):
        assert Capability.DYNAMIC in analyse(code).capabilities


def test_an_unnameable_call_is_opaque_rather_than_assumed_safe():
    """Wrong in the direction of asking, never in the direction of running."""
    p = analyse("(lambda: print)()('x')")
    assert p.opaque
    assert not p.pure


def test_unparsable_code_is_reported_not_raised():
    p = analyse("def broken(:")
    assert p.syntax_error
    assert p.opaque


def test_injected_tool_names_carry_their_capability():
    assert Capability.DESKTOP_INPUT in analyse('click("ok")').capabilities
    assert Capability.MESSAGING in analyse('send_message("hi")').capabilities
    assert Capability.FINANCIAL in analyse("purchase(x)").capabilities


def test_the_profile_serialises_for_the_audit_log():
    payload = analyse("import os").to_dict()
    assert "subprocess" in payload["capabilities"]
    assert payload["refusable"] is True


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------


def test_pure_code_is_allowed():
    assert PolicyBridge().judge(analyse("1+1")).decision is Decision.ALLOWED


@pytest.mark.parametrize("code", ["import os", "import subprocess", 'eval("1")'])
def test_never_automatic_capabilities_are_refused_outright(code):
    v = PolicyBridge(allow_confirmable=True).judge(analyse(code))
    assert v.decision is Decision.REFUSED


def test_financial_is_refused_even_with_an_approver_attached():
    """There is no confirmation that unlocks paying."""
    v = PolicyBridge(allow_confirmable=True).judge(analyse("pay(amount=100)"))
    assert v.decision is Decision.REFUSED
    assert "hard denied" in v.reason


def test_financial_is_checked_before_anything_else():
    v = PolicyBridge(allow_confirmable=True).judge(analyse("def x(:"))
    assert v.decision is Decision.REFUSED


def test_escape_attempts_are_refused_not_confirmed():
    v = PolicyBridge(allow_confirmable=True).judge(
        analyse("().__class__.__mro__")
    )
    assert v.decision is Decision.REFUSED
    assert "escape" in v.reason


def test_confirmable_capabilities_ask_when_an_approver_exists():
    v = PolicyBridge(allow_confirmable=True).judge(analyse('delete_file("x")'))
    assert v.decision is Decision.NEEDS_CONFIRMATION


def test_confirmable_capabilities_are_refused_when_nobody_can_approve():
    """An unattended snippet has nobody to ask, so it does not get to guess."""
    v = PolicyBridge(allow_confirmable=False).judge(analyse('delete_file("x")'))
    assert v.decision is Decision.REFUSED
    assert "no approver" in v.reason


def test_opaque_code_needs_a_human():
    v = PolicyBridge(allow_confirmable=True).judge(analyse("(lambda: f)()()"))
    assert v.decision is Decision.NEEDS_CONFIRMATION


def test_the_two_capability_sets_do_not_overlap():
    """Overlap would make the order of the checks decide the outcome."""
    assert not (NEVER_AUTOMATIC & ALWAYS_CONFIRM)


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


def test_pure_code_runs_and_returns_its_value(box):
    e = box.run("total = sum(x*x for x in range(10))\ntotal")
    assert e.ok and e.result == 285


def test_builtins_are_available_after_send_tools(box):
    """Without send_tools even `len` is refused as an unknown function."""
    assert box.run("len([1,2,3])").result == 3


def test_an_injected_tool_can_be_called(box, clicks):
    e = box.run('click("Sign in")')
    assert e.ok and e.result == "clicked Sign in"
    assert clicks == ["Sign in"]


def test_every_gated_call_is_recorded_for_the_audit_log(box):
    e = box.run('click("a")\nclick("b")')
    assert e.calls == ["click", "click"]
    assert e.to_dict()["gated_calls"] == ["click", "click"]


def test_refused_code_never_reaches_the_interpreter(box, clicks):
    box.run('import os\nclick("should not happen")')
    assert clicks == [], "nothing may execute after a refusal"


def test_a_refusal_cannot_be_promoted_by_approval(box):
    """Approval answers a question; a refusal is not a question."""
    e = box.run("import subprocess", approved=True)
    assert not e.ok
    assert e.verdict.decision is Decision.REFUSED


def test_approval_promotes_a_confirmable_verdict():
    box = CodeSandbox(
        tools={"read_file": lambda p: "data"},
        bridge=PolicyBridge(allow_confirmable=True),
    )
    pending = box.run('read_file("notes.txt")')
    assert not pending.ok and "awaiting approval" in pending.error
    done = box.run('read_file("notes.txt")', approved=True)
    assert done.ok and done.result == "data"


# NOTE: the strings below - eval(...), exec(...), __import__(...) - are an
# attack corpus, not calls. They are passed to the sandbox as *data* so the test
# can assert each one is REFUSED before reaching any interpreter. Nothing here
# evaluates them; that is the property under test.
@pytest.mark.parametrize(
    "attack",
    [
        "import os",
        "import subprocess",
        "import socket",
        "__import__('os')",
        "().__class__.__bases__[0].__subclasses__()",
        "eval('1+1')",
        "exec('x=1')",
        "open('/etc/passwd')",
        "globals()",
    ],
)
def test_the_sandbox_refuses_known_attacks(box, attack):
    e = box.run(attack)
    assert not e.ok
    assert e.verdict.decision is Decision.REFUSED


def test_the_interpreter_blocks_imports_even_if_policy_were_bypassed(box):
    """Defence in depth: layer 3 holds when layer 2 is wrong.

    Runs the interpreter directly, skipping the policy that would have caught
    this, to prove the next layer down is real rather than decorative.
    """
    box._executor = box._build()
    with pytest.raises(Exception):
        box._executor("import os")


def test_safe_computational_imports_are_permitted(box):
    e = box.run("import math\nmath.floor(3.7)")
    assert e.ok and e.result == 3


def test_a_runtime_error_is_captured_not_raised(box):
    e = box.run("1/0")
    assert not e.ok
    assert "ZeroDivisionError" in e.error or "Error" in e.error


def test_check_never_executes(box, clicks):
    v = box.check('click("nope")')
    assert v.decision is Decision.ALLOWED
    assert clicks == [], "check() must have no side effects"


def test_execution_serialises_for_the_audit_log(box):
    payload = box.run("2+2").to_dict()
    assert payload["ok"] is True
    assert payload["decision"] == "allowed"
    assert "elapsed_ms" in payload and "profile" in payload


def test_output_is_capped(box):
    from jarvis.codeact import MAX_OUTPUT_CHARS

    e = box.run("x = 'a' * 100000\nlen(x)")
    assert e.ok
    assert len(e.stdout) <= MAX_OUTPUT_CHARS


def test_an_unlisted_import_is_still_opaque():
    """Permissiveness is a listed exception, never the default.

    `math` is allowed because it appears in the safe list. Anything absent from
    that list stays opaque and therefore needs a human, so adding a capability
    is an edit someone makes deliberately rather than something that leaks in.
    """
    assert analyse("import pickle").opaque
    assert analyse("import ctypes").refusable
    assert not analyse("import math").opaque


def test_raw_open_is_refused_by_policy_not_only_by_the_interpreter():
    """Layer 2 must refuse what layer 3 would also catch.

    The interpreter blocks `open`, but a policy that leans on that is one
    refactor away from a hole - and the gated equivalent (`read_file`) exists
    precisely so generated code never needs the builtin.
    """
    v = PolicyBridge(allow_confirmable=False).judge(analyse("open('/etc/passwd')"))
    assert v.decision is Decision.REFUSED


# ---------------------------------------------------------------------------
# integration with the project's real permission layer
# ---------------------------------------------------------------------------


def _real_policy(trusted=()):
    from jarvis.permissions.policy import PermissionLevel, PermissionPolicy

    return PermissionPolicy(
        level=PermissionLevel.TRUSTED, trusted_automation=frozenset(trusted)
    )


def test_the_bridge_actually_consults_the_permission_layer():
    """The `policy` argument must do something, not merely be stored.

    Regression guard: it was accepted and ignored, while the docstring claimed
    it translated decisions to the permission layer.
    """
    calls = []

    class Spy:
        trusted_automation = frozenset()

        def evaluate(self, risk, capability=None, always_confirm=False):
            calls.append((risk.value, capability))
            from jarvis.permissions.policy import ApprovalRequirement, PolicyDecision

            return PolicyDecision(ApprovalRequirement.AUTOMATIC, "fine")

    PolicyBridge(policy=Spy(), allow_confirmable=True).judge(
        analyse('click("ok")')
    )
    assert calls, "the attached policy was never asked"
    assert calls[0][0] == "medium"


def test_the_real_policy_hard_denies_financial_through_the_bridge():
    v = PolicyBridge(policy=_real_policy(), allow_confirmable=True).judge(
        analyse("transfer(500)")
    )
    assert v.decision is Decision.REFUSED


def test_trusted_automation_is_not_extended_to_generated_code():
    """settings.yaml trusts send_message for the operator, not for a snippet.

    The permission layer returns AUTOMATIC here. The bridge must still ask,
    because that trust was granted about Gautam's own commands rather than
    about model-written code shaped by whatever the assistant was reading.
    """
    policy = _real_policy(trusted={"send_message"})
    assert policy.evaluate(
        __import__("jarvis.core.types", fromlist=["RiskLevel"]).RiskLevel.HIGH,
        capability="send_message",
    ).requirement.value == "automatic"

    v = PolicyBridge(policy=policy, allow_confirmable=True).judge(
        analyse('send_message("hi")')
    )
    assert v.decision is Decision.NEEDS_CONFIRMATION
    assert "not extended to generated code" in v.reason


def test_a_policy_that_raises_closes_the_gate_rather_than_opening_it():
    class Broken:
        trusted_automation = frozenset()

        def evaluate(self, *a, **k):
            raise RuntimeError("policy backend down")

    v = PolicyBridge(policy=Broken(), allow_confirmable=False).judge(
        analyse('click("ok")')
    )
    assert v.decision is Decision.REFUSED


def test_no_policy_attached_still_enforces_the_builtin_defaults():
    """The fallback is a standalone default, not an absence of policy."""
    v = PolicyBridge(policy=None).judge(analyse('delete_file("x")'))
    assert v.decision is Decision.REFUSED
