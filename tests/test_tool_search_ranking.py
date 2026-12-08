"""tool_search must not load the desktop-control schema for a web task."""

import pytest

from src.tools.ToolManager import ToolManager


@pytest.fixture
def manager():
    return ToolManager({})


def names(outcome):
    return [match["name"] for match in outcome["matches"]]


@pytest.mark.parametrize(
    "query",
    [
        "open a web page, navigate to URL, interact with browser",
        "click buttons and fill forms on a website in the browser",
        "use the browser to log in",
    ],
)
def test_browser_queries_load_browser_use_without_computer_use(manager, query):
    found = names(manager._search_and_activate_tools(query, 3))
    assert found[0] == "browser_use"
    assert "computer_use" not in found


def test_unrelated_low_scoring_tools_are_not_activated(manager):
    outcome = manager._search_and_activate_tools(
        "open a web page, navigate to URL, interact with browser", 3
    )
    best = max(match["relevance"] for match in outcome["matches"])
    assert all(
        match["relevance"] >= manager.MIN_RELATIVE_SEARCH_SCORE * best
        for match in outcome["matches"]
    )
    assert set(names(outcome)) == {"browser_use", "web_fetch"}


def test_a_tool_named_in_the_query_is_always_kept(manager):
    found = names(manager._search_and_activate_tools("use computer_use and browser_use", 3))
    assert {"computer_use", "browser_use"} <= set(found)


def test_file_editing_queries_keep_their_related_tools(manager):
    found = names(manager._search_and_activate_tools("edit a file and run the tests", 3))
    assert {"edit_file", "write_file"} <= set(found)


@pytest.mark.parametrize(
    "query",
    [
        "control the desktop screen with mouse and keyboard",
        "use my computer to open a native app",
    ],
)
def test_desktop_queries_still_find_computer_use(manager, query):
    assert "computer_use" in names(manager._search_and_activate_tools(query, 3))
