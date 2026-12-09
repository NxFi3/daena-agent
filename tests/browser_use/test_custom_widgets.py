"""Generic web apps: clickable divs, delayed transitions, loose waits and queries."""

import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

import pytest

from .conftest import ok

pytestmark = pytest.mark.browser

PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>App</title>
<style>.opt{cursor:pointer;padding:8px;border:1px solid #888}.opt.selected{background:#cde}</style></head>
<body>
<h2 id="q">Question 1 of 2</h2>
<div id="opts">
 <div class="opt" onclick="pick(this)"><span>Alpha</span></div>
 <div class="opt" onclick="pick(this)"><span>Beta</span></div>
</div>
<button id="next" disabled onclick="go()">Next</button>
<p id="state">idle</p>
<script>
function pick(el){document.querySelectorAll('.opt').forEach(o=>o.classList.remove('selected'));
 el.classList.add('selected');document.querySelector('#next').disabled=false;}
function go(){const b=document.querySelector('#next');b.disabled=true;b.textContent='Sending...';
 fetch('/slow?'+Date.now()).then(()=>{document.querySelector('#q').textContent='Question 2 of 2';b.textContent='Next';
  document.querySelectorAll('.opt').forEach(o=>o.classList.remove('selected'));});}
</script></body></html>"""


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("widgets")
    (root / "index.html").write_text(PAGE)

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith("/slow"):
                time.sleep(0.8)  # a slow API call behind the 'Sending...' state
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")
                return
            super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(root)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def test_clickable_divs_are_controls_and_selection_is_visible(browser, site):
    data = ok(browser, "open", url=site)["observation"]
    opts = [e for e in data["elements"] if e.get("clickable")]
    assert [e["name"] for e in opts] == ["Alpha", "Beta"]  # outermost pointer element, once each
    assert all(e["role"] == "control" for e in opts)
    after = ok(browser, "click", target={"ref": opts[1]["ref"]})["observation"]
    chosen = [e for e in after["elements"] if e.get("selected")]
    assert [e["name"] for e in chosen] == ["Beta"]


def test_click_waits_for_the_page_to_settle(browser, site):
    ok(browser, "open", url=site)
    ok(browser, "click", target={"text": "Alpha"})
    data = ok(browser, "click", target={"role": "button", "name": "Next"})["observation"]
    # No stale "Sending..." in the result of the click itself.
    assert "Sending" not in data["text"]


def test_observe_query_never_hides_everything(browser, site):
    ok(browser, "open", url=site)
    data = ok(browser, "observe", query="please find the option called Alpha radio button")["observation"]
    assert data["elements"] and "query_note" in data


def test_wait_text_is_substring_and_state_without_target_is_lenient(browser, site):
    ok(browser, "open", url=site)
    ok(browser, "wait", state="visible", text="Question 1")
    data = ok(browser, "wait", state="visible")
    assert "note" in data


def test_mouse_click_selects_a_widget(browser, site):
    ok(browser, "open", url=site)
    data = ok(browser, "click", target={"text": "Beta"}, mouse=True)["observation"]
    assert [e["name"] for e in data["elements"] if e.get("selected")] == ["Beta"]
