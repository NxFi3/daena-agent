"""Semantic `label` targets must also find buttons, links and tabs by name.

Regression for a real run: ``{"label": "بعدی"}`` timed out on a ``<button>``
because Playwright's get_by_label only matches <label>/aria-label, while the
radio buttons inside ``<label>`` elements worked. A small model had no way to
tell why, and repeated the same call.
"""

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import threading

import pytest

from .conftest import ok

pytestmark = pytest.mark.browser

PAGE = """<!doctype html><html lang="fa" dir="rtl"><head><meta charset="utf-8"><title>Quiz</title></head>
<body>
<h2 id="question">پایتخت استرالیا کدام شهر است؟</h2>
<label><input type="radio" name="a" value="0" onchange="document.querySelector('#next').disabled=false">کانبرا</label>
<label><input type="radio" name="a" value="1" onchange="document.querySelector('#next').disabled=false">سیدنی</label>
<button id="next" disabled onclick="document.querySelector('#status').textContent='next'">بعدی</button>
<a href="#docs" onclick="document.querySelector('#status').textContent='docs'">Open docs</a>
<div role="tab" tabindex="0" onclick="document.querySelector('#status').textContent='tab'">Settings</div>
<label>Name<input id="name"></label>
<button onclick="document.querySelector('#status').textContent='a'">Save</button>
<button onclick="document.querySelector('#status').textContent='b'">Save</button>
<button aria-label="Close dialog" onclick="document.querySelector('#status').textContent='closed'">x</button>
<p id="status">ready</p>
</body></html>"""


@pytest.fixture(scope="module")
def quiz_site(tmp_path_factory):
    root = tmp_path_factory.mktemp("label-site")
    (root / "index.html").write_text(PAGE)

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), functools.partial(Handler, directory=str(root))
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()
    thread.join()


def status(observation):
    return next(
        line for line in observation["text"].splitlines() if line.strip() in
        {"ready", "next", "docs", "tab", "closed", "a", "b"}
    ).strip()


def test_label_finds_a_button_by_its_text(browser, quiz_site):
    ok(browser, "open", url=quiz_site)
    ok(browser, "click", target={"label": "کانبرا"})  # radio inside <label>
    data = ok(browser, "click", target={"label": "بعدی"})["observation"]
    assert status(data) == "next"


def test_label_finds_link_and_tab_by_name(browser, quiz_site):
    ok(browser, "open", url=quiz_site)
    assert status(ok(browser, "click", target={"label": "Open docs"})["observation"]) == "docs"
    assert status(ok(browser, "click", target={"label": "Settings"})["observation"]) == "tab"


def test_label_still_prefers_real_labels_and_aria_labels(browser, quiz_site):
    ok(browser, "open", url=quiz_site)
    ok(browser, "fill", target={"label": "Name"}, text="Ada")
    data = ok(browser, "click", target={"label": "Close dialog"})["observation"]
    assert status(data) == "closed"


def test_label_with_two_matching_buttons_is_still_ambiguous(browser, quiz_site):
    ok(browser, "open", url=quiz_site)
    result = browser.execute("click", target={"label": "Save"})
    assert not result.success
    assert result.content["error"]["code"] == "target_ambiguous"


def test_missing_target_fails_with_refs_that_can_be_used_next(browser, quiz_site):
    ok(browser, "open", url=quiz_site)
    ok(browser, "click", target={"label": "کانبرا"})
    result = browser.execute(
        "click", target={"label": "Next question"}, timeout_ms=1500
    )
    assert not result.success
    error = result.content["error"]
    assert error["code"] == "timeout"  # existing contract: a missing locator times out
    assert "Call log" not in error["message"]
    assert "No element matches" in error["message"]
    suggestions = result.content["suggestions"]
    assert len(suggestions) <= 8
    # The failed call re-observes, so these refs belong to the current page.
    suggested = next(s for s in suggestions if s["name"] == "بعدی")
    assert suggested["ref"] in error["message"]
    data = ok(browser, "click", target={"ref": suggested["ref"]})["observation"]
    assert status(data) == "next"


def test_an_existing_but_disabled_control_keeps_the_raw_timeout(browser, quiz_site):
    ok(browser, "open", url=quiz_site)
    result = browser.execute("click", target={"label": "بعدی"}, timeout_ms=1200)
    assert not result.success
    assert result.content["error"]["code"] == "timeout"
    assert "No element matches" not in result.content["error"]["message"]
    assert "suggestions" not in result.content
