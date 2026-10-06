"""Real browser tests. Opt in with `pytest -m browser`.

These launch Chromium and use the network, so they are excluded by default.
"""

from __future__ import annotations

import pytest
import pytest_asyncio

from jarvis.permissions.confirmation import PermissionManager
from jarvis.permissions.policy import PermissionLevel, PermissionPolicy
from jarvis.tools.base import ExecutionStatus
from jarvis.tools.browser.session import BrowserSession
from jarvis.tools.browser.tools import browser_tools, normalize_url
from jarvis.tools.registry import ToolRegistry
from jarvis.tools.runner import ToolRunner

pytestmark = pytest.mark.browser


@pytest_asyncio.fixture
async def runner(tmp_path):
    session = BrowserSession(tmp_path / "browser-profile", headless=True)
    registry = ToolRegistry()
    registry.register_all(browser_tools(session))
    yield ToolRunner(
        registry=registry,
        policy=PermissionPolicy(PermissionLevel.STANDARD),
        permissions=PermissionManager(confirmation_handler=lambda r: True),
    )
    await session.close()


@pytest.mark.asyncio
async def test_navigate_loads_a_real_page(runner):
    result = await runner.execute(
        "browser_navigate", {"url": "https://example.com"}
    )

    assert result.ok, result.error
    assert "example.com" in result.output["url"]
    assert "Example" in result.output["title"]


@pytest.mark.asyncio
async def test_extract_reads_real_page_text(runner):
    await runner.execute("browser_navigate", {"url": "https://example.com"})

    result = await runner.execute("browser_extract", {"what": "text"})

    assert result.ok, result.error
    assert "example domain" in result.output.lower()
    assert "documentation examples" in result.output.lower()


@pytest.mark.asyncio
async def test_extract_returns_real_links(runner):
    await runner.execute("browser_navigate", {"url": "https://example.com"})

    result = await runner.execute("browser_extract", {"what": "links"})

    assert result.ok, result.error
    assert any("iana.org" in link["url"] for link in result.output)


@pytest.mark.asyncio
async def test_search_returns_real_results(runner):
    result = await runner.execute(
        "browser_search", {"query": "python programming language", "limit": 5}
    )

    assert result.ok, result.error
    assert len(result.output) >= 1
    assert all(r["url"].startswith("http") for r in result.output)


@pytest.mark.asyncio
async def test_click_navigates_the_real_page(runner):
    await runner.execute("browser_navigate", {"url": "https://example.com"})

    result = await runner.execute("browser_click", {"selector": "a"})

    assert result.ok, result.error
    assert "iana.org" in result.output["url"].lower()


@pytest.mark.asyncio
async def test_navigate_to_a_bad_host_fails_honestly(runner):
    result = await runner.execute(
        "browser_navigate", {"url": "https://this-host-does-not-exist-zzqq.invalid"}
    )

    assert not result.ok
    assert "could not load" in result.error


@pytest.mark.asyncio
async def test_extract_with_unmatched_selector_fails(runner):
    await runner.execute("browser_navigate", {"url": "https://example.com"})

    result = await runner.execute(
        "browser_extract", {"what": "text", "selector": "#nothing-here-zzz"}
    )

    assert not result.ok
    assert "matched nothing" in result.error


@pytest.mark.asyncio
async def test_download_requires_approval(tmp_path):
    """A denied download must not write anything."""
    session = BrowserSession(tmp_path / "profile", headless=True)
    registry = ToolRegistry()
    registry.register_all(browser_tools(session))
    runner = ToolRunner(
        registry=registry,
        policy=PermissionPolicy(PermissionLevel.STANDARD),
        permissions=PermissionManager(confirmation_handler=lambda r: False),
    )

    try:
        result = await runner.execute(
            "browser_download",
            {"selector": "a", "directory": str(tmp_path / "dl")},
        )
        assert result.status == ExecutionStatus.DENIED
        assert not (tmp_path / "dl").exists()
    finally:
        await session.close()


# ---- url handling (no browser needed) --------------------------------------


def test_bare_domain_gets_https():
    assert normalize_url("example.com") == "https://example.com"


def test_existing_scheme_is_preserved():
    assert normalize_url("http://example.com") == "http://example.com"


@pytest.mark.parametrize("url", ["file:///C:/Windows/win.ini", "javascript:alert(1)"])
def test_dangerous_schemes_are_refused(url):
    from jarvis.tools.base import ToolError

    with pytest.raises(ToolError):
        normalize_url(url)

