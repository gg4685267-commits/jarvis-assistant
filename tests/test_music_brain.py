"""Music commands that used to get stuck: routed straight, decided well, played in his browser."""

import asyncio
from datetime import datetime

import pytest

from jarvis.fastpath.router import FastPathRouter, Tier
from jarvis.music.brain import MusicBrain, category_of, context_category, is_generic, leftover
from jarvis.music.catalog import CatalogSong
from jarvis.tools.music import PlayMusicTool


class FakeYT:
    def __init__(self, featured):
        self.featured, self.searches = featured, []

    def search(self, query, filter="songs", limit=5):
        self.searches.append((query, filter))
        return self.featured.get(query, []) if filter == "featured_playlists" else []

    def get_playlist(self, pid, limit=1):
        return {"tracks": [{"videoId": f"first-of-{pid}"}]}


class FakeCatalog:
    def __init__(self, songs=None, featured=None):
        self.songs = songs or {}
        self.yt = FakeYT(featured or {})

    def search(self, query, limit=5):
        return self.songs.get(query, [])[:limit]

    def _yt(self):
        return self.yt


def brain(tmp_path, **kw):
    kw.setdefault("history_path", tmp_path / "history.json")
    return MusicBrain(**kw)


# ---- understanding the request -------------------------------------------------------


@pytest.mark.parametrize("text, category", [
    ("workout music", "workout"), ("gym songs", "workout"), ("romantic songs", "romantic"),
    ("hindi romantic songs", "romantic"), ("bhajan", "bhakti"), ("lofi", "lofi"),
    ("punjabi songs", "punjabi"), ("sad songs", "sad"), ("music for work", "work"),
    ("kesariya", None), ("arz kiya hai", None),
])
def test_categories(text, category):
    assert category_of(text) == category


def test_generic_requests():
    assert all(is_generic(t) for t in ("some music", "music", "a song", "kuch gaane", "something"))
    assert not is_generic("kesariya")


def test_only_category_words_means_a_playlist_a_name_means_a_song():
    assert leftover("hindi romantic songs") == ""
    assert leftover("arijit singh romantic songs") == "arijit singh"


def test_context_picks_work_music_in_vs_code_and_by_the_hour_otherwise():
    assert context_category(datetime(2026, 10, 5, 14), "main.py - Visual Studio Code") == "work"
    assert context_category(datetime(2026, 10, 5, 7), "Edge") == "morning"
    assert context_category(datetime(2026, 10, 5, 23, 30), "") == "relax"
    assert context_category(datetime(2026, 10, 5, 19), "") == "bollywood"


# ---- deciding what to play -------------------------------------------------------------


def test_a_named_song_plays_the_exact_track(tmp_path):
    catalog = FakeCatalog(songs={"arz kiya hai": [CatalogSong("abc", "Arz Kiya Hai", ["Anuv Jain"])]})
    plan = brain(tmp_path, catalog=catalog).plan("arz kiya hai", "youtube")
    assert plan.kind == "song" and plan.url == "https://www.youtube.com/watch?v=abc"
    assert "Anuv Jain" in plan.label


def test_on_them_is_speech_not_a_site(tmp_path):
    featured = {"latest bollywood hits": [{"browseId": "VLPLhits", "title": "Hindi Hits 2025",
                                           "author": "YouTube Music"}]}
    plan = brain(tmp_path, catalog=FakeCatalog(featured=featured),
                 clock=lambda: datetime(2026, 10, 5, 19)).plan("some music on them", "youtube")
    assert plan.kind == "playlist" and plan.url.endswith("&list=PLhits")


def test_a_mode_plays_its_official_playlist_from_the_first_track(tmp_path):
    featured = {"deep focus instrumental music": [
        {"browseId": "VLjunk", "title": "Focus ringtone 2025", "author": "Someone"},
        {"browseId": "VLPLfocus", "title": "Classical Focus", "author": "YouTube Music"}]}
    plan = brain(tmp_path, catalog=FakeCatalog(featured=featured)).plan("work mode")
    assert plan.label.startswith("Classical Focus")
    assert plan.url == "https://www.youtube.com/watch?v=first-of-PLfocus&list=PLfocus"


def test_some_music_twice_does_not_repeat_the_playlist(tmp_path):
    featured = {"latest bollywood hits": [
        {"browseId": "VLa", "title": "Hindi Hits 2025", "author": "YouTube Music"},
        {"browseId": "VLb", "title": "Bollywood Hitlist", "author": "YouTube Music"}]}
    b = brain(tmp_path, catalog=FakeCatalog(featured=featured), clock=lambda: datetime(2026, 10, 5, 19))
    first, second = b.plan("some music"), b.plan("some music")
    assert first.url != second.url


def test_spotify_search_and_other_sites(tmp_path):
    b = brain(tmp_path, catalog=FakeCatalog())
    assert b.plan("kesariya", "spotify").url == "spotify:search:kesariya"
    assert b.plan("aditya singh", "youtube", "search").url.endswith("search_query=aditya+singh")
    assert b.plan("lofi beats", "soundcloud").url.startswith("https://soundcloud.com/search")


def test_nothing_found_is_none(tmp_path):
    assert brain(tmp_path, catalog=FakeCatalog()).plan("zzqx unknown words") is None


# ---- the tool ---------------------------------------------------------------------------


class Ctx:
    dry_run = False


def test_tool_opens_the_plan_in_the_default_browser(tmp_path):
    opened = []
    catalog = FakeCatalog(songs={"kesariya": [CatalogSong("k1", "Kesariya", ["Arijit Singh"])]})
    tool = PlayMusicTool(brain=brain(tmp_path, catalog=catalog), opener=opened.append)
    result = asyncio.run(tool.run({"query": "kesariya"}, Ctx()))
    assert result.ok and opened == ["https://www.youtube.com/watch?v=k1"]
    assert result.observation == "Playing Kesariya — Arijit Singh."


def test_tool_reports_nothing_to_play(tmp_path):
    tool = PlayMusicTool(brain=brain(tmp_path, catalog=FakeCatalog()), opener=lambda url: None)
    assert not asyncio.run(tool.run({"query": "zzqx"}, Ctx())).ok


# ---- routing: the phrasings that got stuck on 2026-10-04 -----------------------------------


@pytest.mark.parametrize("text, args", [
    ("open youtube and play some music on them", {"query": "some music on them", "site": "youtube", "mode": "play"}),
    ("open youtube and play arz kiya hai", {"query": "arz kiya hai", "site": "youtube", "mode": "play"}),
    ("play some music", {"query": "some music", "site": "", "mode": "play"}),
    ("work mode", {"query": "work mode", "site": "", "mode": "play"}),
    ("party mode", {"query": "party mode", "site": "", "mode": "play"}),
    ("play workout music", {"query": "workout music", "site": "", "mode": "play"}),
])
def test_music_phrasings_route_directly(text, args):
    decision = FastPathRouter().route(text)
    assert decision.tier is Tier.DIRECT and decision.tool_name == "play_music"
    assert decision.tool_args == args


def test_close_all_tabs_means_the_default_browser():
    from jarvis.tools.computer.apps import _TABS, default_browser_exe

    assert default_browser_exe().endswith(".exe")
    assert _TABS.search("all the tabs") and _TABS.search("close all the tab rather than the terminal")
    assert not _TABS.search("terminal") and not _TABS.search("tableau")


def test_typed_approval_words(monkeypatch):
    from types import SimpleNamespace

    from jarvis.commands import actions

    request = SimpleNamespace(risk_level=SimpleNamespace(value="medium"), description="close Edge",
                              tool_name="close_application", tool_args={"name": "msedge"})
    for typed, expected in (("  YES \r\n", True), ("haan", True), ("ha", True), ("no", False), ("", False)):
        monkeypatch.setattr("builtins.input", lambda prompt, t=typed: t)
        assert actions.console_confirm(request) is expected
