"""The command line: value coercion, argument wiring, and exit codes.

The CLI is the surface a person actually types at, so the things pinned here
are the ones that would silently do the wrong thing: a value like "false"
becoming the string "false" instead of a boolean, a destructive command
skipping its confirmation, or a failure returning 0 as if it had worked.
"""

from types import SimpleNamespace

import pytest

from jarvis import cli


# --------------------------------------------------------------------------
# _coerce - what a typed value turns into
# --------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["true", "TRUE", " yes ", "on", "On"])
def test_truthy_words_become_true(raw):
    assert cli._coerce(raw) is True


@pytest.mark.parametrize("raw", ["false", "FALSE", " no ", "off", "Off"])
def test_falsey_words_become_false(raw):
    assert cli._coerce(raw) is False


def test_numbers_are_coerced_not_left_as_text():
    assert cli._coerce("42") == 42
    assert isinstance(cli._coerce("42"), int)
    assert cli._coerce("3.5") == 3.5
    assert cli._coerce("-7") == -7


def test_json_structures_survive_the_command_line():
    assert cli._coerce('["a", "b"]') == ["a", "b"]
    assert cli._coerce('{"k": 1}') == {"k": 1}
    assert cli._coerce("null") is None


def test_plain_text_stays_plain_text():
    assert cli._coerce("hello") == "hello"
    assert cli._coerce("C:/notes/a.md") == "C:/notes/a.md"
    assert cli._coerce("") == ""


# --------------------------------------------------------------------------
# build_parser - the wiring
# --------------------------------------------------------------------------


def test_a_command_is_required():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])


def test_unknown_commands_are_rejected():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["definitely-not-a-command"])


def test_calibrate_flags_reach_the_handler():
    args = cli.build_parser().parse_args(["calibrate", "--force", "--no-animate"])

    assert args.func is cli.cmd_calibrate
    assert args.force is True
    assert args.no_animate is True


def test_calibrate_defaults_are_off():
    args = cli.build_parser().parse_args(["calibrate"])

    assert args.force is False
    assert args.no_animate is False


def test_recalibrate_takes_an_optional_section():
    parser = cli.build_parser()

    assert parser.parse_args(["recalibrate"]).section is None
    assert parser.parse_args(["recalibrate", "--section", "voice"]).section == "voice"


def test_update_profile_takes_three_positionals():
    args = cli.build_parser().parse_args(["update-profile", "voice", "speed", "1.5"])

    assert args.func is cli.cmd_update_profile
    assert (args.section, args.key, args.value) == ("voice", "speed", "1.5")


def test_update_profile_needs_all_three():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["update-profile", "voice", "speed"])


def test_show_profile_can_ask_for_raw_json():
    parser = cli.build_parser()

    assert parser.parse_args(["show-profile"]).json is False
    assert parser.parse_args(["show-profile", "--json"]).json is True


def test_reset_profile_confirmation_is_opt_out_not_default():
    parser = cli.build_parser()

    assert parser.parse_args(["reset-profile"]).yes is False
    assert parser.parse_args(["reset-profile", "--yes"]).yes is True


def test_task_subcommands_are_required():
    parser = cli.build_parser()

    with pytest.raises(SystemExit):
        parser.parse_args(["task"])

    args = parser.parse_args(["task", "status", "abc123"])
    assert args.task_command == "status"
    assert args.task_id == "abc123"

    assert parser.parse_args(["task", "cancel"]).task_id is None


def test_numeric_options_are_typed_with_sensible_defaults():
    parser = cli.build_parser()

    assert parser.parse_args(["audit"]).limit == 30
    assert parser.parse_args(["audit", "--limit", "5"]).limit == 5
    assert parser.parse_args(["what-was-i-doing"]).hours == 12
    assert parser.parse_args(["what-was-i-doing", "--hours", "48"]).hours == 48
    assert parser.parse_args(["screen"]).since == 60.0
    assert parser.parse_args(["screen"]).lines == 15
    assert parser.parse_args(["watch"]).seconds == 30.0


def test_verbose_is_a_global_flag():
    assert cli.build_parser().parse_args(["-v", "audit"]).verbose is True
    assert cli.build_parser().parse_args(["audit"]).verbose is False


def test_every_subcommand_binds_a_handler():
    parser = cli.build_parser()
    commands = [
        ["tools"],
        ["execute", "open notepad"],
        ["approve"],
        ["deny"],
        ["permissions"],
        ["emergency-stop"],
        ["audit"],
        ["what-was-i-doing"],
        ["continue"],
        ["workflows"],
        ["automations"],
        ["health"],
        ["screen"],
        ["watch"],
        ["privacy"],
        ["habits"],
    ]
    for argv in commands:
        assert callable(parser.parse_args(argv).func), argv


# --------------------------------------------------------------------------
# Profile commands
# --------------------------------------------------------------------------


class FakeProfile:
    version = 3

    def __init__(self, values=None):
        self._values = values or {}

    def model_dump_json(self, indent=2):
        return '{"voice": {}}'

    def get(self, section, key):
        return self._values.get((section, key))


class FakeEngine:
    def __init__(self, profile=None, needs=False, reset_result=True, update_error=None):
        self._profile = profile
        self._needs = needs
        self._reset_result = reset_result
        self._update_error = update_error
        self.updates = []
        self.reset_calls = 0

    def needs_calibration(self):
        return self._needs

    def load_profile(self):
        return self._profile

    def update(self, section, key, value):
        if self._update_error:
            raise self._update_error
        self.updates.append((section, key, value))
        return FakeProfile({(section, key): value})

    def reset(self):
        self.reset_calls += 1
        return self._reset_result


@pytest.fixture
def engine(monkeypatch):
    """Install a fake calibration engine behind cli._engine()."""

    def install(**kwargs):
        fake = FakeEngine(**kwargs)
        monkeypatch.setattr(cli, "_engine", lambda: fake)
        return fake

    return install


@pytest.mark.asyncio
async def test_show_profile_reports_when_there_is_nothing_to_show(engine, capsys):
    engine(profile=None)

    assert await cli.cmd_show_profile(SimpleNamespace(json=False)) == 1
    assert "No profile yet" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_show_profile_json_prints_raw_json(engine, capsys, monkeypatch):
    engine(profile=FakeProfile())
    monkeypatch.setattr(cli, "render_profile", lambda profile: None)

    assert await cli.cmd_show_profile(SimpleNamespace(json=True)) == 0
    assert '{"voice": {}}' in capsys.readouterr().out


@pytest.mark.asyncio
async def test_show_profile_renders_when_not_asked_for_json(engine, monkeypatch):
    engine(profile=FakeProfile())
    rendered = []
    monkeypatch.setattr(cli, "render_profile", lambda profile: rendered.append(profile))

    assert await cli.cmd_show_profile(SimpleNamespace(json=False)) == 0
    assert len(rendered) == 1


@pytest.mark.asyncio
async def test_update_profile_coerces_the_value_before_storing_it(engine, capsys):
    fake = engine()
    args = SimpleNamespace(section="security", key="confirm_deletes", value="false")

    assert await cli.cmd_update_profile(args) == 0
    assert fake.updates == [("security", "confirm_deletes", False)]
    assert "security.confirm_deletes" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_update_profile_rejects_an_unknown_key(engine, capsys):
    engine(update_error=ValueError("no such section 'nope'"))
    args = SimpleNamespace(section="nope", key="k", value="1")

    assert await cli.cmd_update_profile(args) == 2
    assert "no such section" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_reset_needs_the_word_reset_typed_out(engine, monkeypatch, capsys):
    fake = engine()
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")

    assert await cli.cmd_reset_profile(SimpleNamespace(yes=False)) == 1
    assert fake.reset_calls == 0
    assert "Cancelled" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_reset_proceeds_once_confirmed(engine, monkeypatch):
    fake = engine()
    monkeypatch.setattr("builtins.input", lambda prompt="": "  RESET  ")

    assert await cli.cmd_reset_profile(SimpleNamespace(yes=False)) == 0
    assert fake.reset_calls == 1


@pytest.mark.asyncio
async def test_an_interrupted_confirmation_cancels_rather_than_resets(
    engine, monkeypatch
):
    fake = engine()

    def interrupted(prompt=""):
        raise EOFError

    monkeypatch.setattr("builtins.input", interrupted)

    assert await cli.cmd_reset_profile(SimpleNamespace(yes=False)) == 1
    assert fake.reset_calls == 0


@pytest.mark.asyncio
async def test_yes_skips_the_prompt_entirely(engine, monkeypatch):
    fake = engine()

    def must_not_be_called(prompt=""):
        raise AssertionError("--yes must not prompt")

    monkeypatch.setattr("builtins.input", must_not_be_called)

    assert await cli.cmd_reset_profile(SimpleNamespace(yes=True)) == 0
    assert fake.reset_calls == 1


@pytest.mark.asyncio
async def test_resetting_nothing_is_not_reported_as_success(engine, capsys):
    engine(reset_result=False)

    assert await cli.cmd_reset_profile(SimpleNamespace(yes=True)) == 1
    assert "No profile to reset" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_calibrate_refuses_to_redo_itself_without_force(engine, capsys):
    engine(needs=False)
    args = SimpleNamespace(force=False, no_animate=True)

    assert await cli.cmd_calibrate(args) == 1
    assert "Already calibrated" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_recalibrating_an_unknown_section_exits_two(engine, monkeypatch):
    class Failing(FakeEngine):
        async def recalibrate(self, reviewer, section=None):
            raise ValueError(f"unknown section {section!r}")

    fake = Failing()
    monkeypatch.setattr(cli, "_engine", lambda: fake)
    monkeypatch.setattr(
        cli, "ConsoleReviewer", lambda *a, **k: SimpleNamespace(banner=lambda **kw: None)
    )
    args = SimpleNamespace(section="nope", no_animate=True)

    assert await cli.cmd_recalibrate(args) == 2


# --------------------------------------------------------------------------
# main - exit codes
# --------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _quiet_utf8(monkeypatch):
    monkeypatch.setattr(cli, "enable_utf8_output", lambda: None)


def test_main_returns_the_commands_exit_code(monkeypatch):
    async def handler(args):
        return 7

    monkeypatch.setattr(cli, "cmd_show_profile", handler)

    assert cli.main(["show-profile"]) == 7


def test_main_reports_an_interrupt_as_130(monkeypatch):
    async def handler(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "cmd_show_profile", handler)

    assert cli.main(["show-profile"]) == 130


def test_main_still_exits_nonzero_for_a_bad_command():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["not-a-command"])

    assert exit_info.value.code != 0
