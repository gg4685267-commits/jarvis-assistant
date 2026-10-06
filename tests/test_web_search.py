import asyncio

from jarvis.tools.base import ToolContext
from jarvis.tools.web_search import WebSearchTool, search_url


def test_url_is_a_google_results_page():
    assert search_url("weather in delhi") == "https://www.google.com/search?q=weather+in+delhi"


def test_opens_the_default_browser_once():
    opened = []
    tool = WebSearchTool(opener=opened.append)
    result = asyncio.run(tool.run({"query": "ipl score"}, ToolContext()))
    assert result.ok
    assert opened == ["https://www.google.com/search?q=ipl+score"]


def test_empty_query_opens_nothing():
    opened = []
    result = asyncio.run(WebSearchTool(opener=opened.append).run({"query": " "}, ToolContext()))
    assert not result.ok and opened == []
