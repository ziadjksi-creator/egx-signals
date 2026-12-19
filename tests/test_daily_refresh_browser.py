"""2.29.3: the owner's top priority — the تنبؤ and التوقعات lists must move to the new night when the refresh button
is pressed, without reloading the page (the Android app keeps the page open for days).

test_daily_refresh.py checks refreshDaily() in node with stubbed drawing; this one opens the real page in Chromium:
it serves an OLD night first, opens تنبؤ and التوقعات, then serves the new files plus a newer signals.json, presses
the refresh button (#rf) and checks the new night is drawn in the same page. Skipped when Playwright or its browser
is not installed (CI's checks job), so it runs on the daily review machine and on any developer machine."""
import copy
import datetime as dt
import functools
import http.server
import json
import threading
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"

pw = pytest.importorskip("playwright.sync_api")


def _prev_session(day):
    from engine.calendar_egx import Calendar
    c, d = Calendar(), dt.date.fromisoformat(day) - dt.timedelta(days=1)
    while not c.is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d.isoformat()


def _next_session(day):
    from engine.calendar_egx import Calendar
    c, d = Calendar(), dt.date.fromisoformat(day) + dt.timedelta(days=1)
    while not c.is_trading_day(d):
        d += dt.timedelta(days=1)
    return d.isoformat()


def _old_copy(new, old_day):
    """The same file as it looked one session earlier: tonight on the previous session, last booked day not there."""
    old = copy.deepcopy(new)
    old["tonight"]["date"] = old_day
    old["tonight"].pop("booked", None)
    old["days"] = [d for d in old.get("days") or [] if d.get("date") < new["tonight"]["date"]]
    for d in old["days"]:
        if d.get("date") == old_day:
            for k in ("done", "hits", "top_hits", "top_up"):
                d.pop(k, None)
    return old


class _Server:
    """Serves docs/ but answers the daily files from a dict that the test can swap between the two nights."""

    def __init__(self):
        self.over = {}
        srv = self

        class H(http.server.SimpleHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):  # noqa: N802 - http.server API
                name = self.path.split("?")[0].lstrip("/")
                if name in srv.over:
                    body = json.dumps(srv.over[name], ensure_ascii=False).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                super().do_GET()

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(H, directory=str(DOCS)))
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/index.html"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


def _text(page, view):
    page.evaluate(f"go('{view}')")
    page.wait_for_timeout(600)
    return page.evaluate("document.body.innerText")


def test_refresh_button_moves_tanabbo2_and_forecast_to_the_new_night():
    def load(f):
        return json.loads((DOCS / f).read_text(encoding="utf-8"))

    jc, fc, sig = load("jumpcast.json"), load("forecast.json"), load("signals.json")
    new_day = jc["tonight"]["date"]
    if fc.get("tonight", {}).get("date") != new_day:
        pytest.skip("forecast and jumpcast are on different nights in this checkout")
    old_day = _prev_session(new_day)
    old_sig = dict(sig, generated_at="2000-01-01T00:00:00Z")
    srv = _Server()
    srv.over = {"jumpcast.json": _old_copy(jc, old_day), "forecast.json": _old_copy(fc, old_day), "signals.json": old_sig}
    try:
        with pw.sync_playwright() as p:
            try:
                b = p.chromium.launch()
            except Exception as e:  # noqa: BLE001 - browser binary missing on this machine
                pytest.skip(f"no Chromium for Playwright: {e}")
            ctx = b.new_context(viewport={"width": 390, "height": 844})
            ctx.add_init_script("try{localStorage.setItem('onb2','1')}catch(e){}")
            ctx.route("**/fonts.googleapis.com/**", lambda r: r.abort())
            ctx.route("**/fonts.gstatic.com/**", lambda r: r.abort())
            page = ctx.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(srv.url)
            page.wait_for_function("window.__ok===true", timeout=15000)
            marks = page.evaluate("window.__same_page = performance.timeOrigin")
            old_d, new_d, next_d = (page.evaluate(f"fcDate('{d}')") for d in (old_day, new_day, _next_session(new_day)))
            assert len({old_d, new_d, next_d}) == 3
            cast0, fc0 = _text(page, "cast"), _text(page, "fc")
            assert f"للجلسة الجاية: {new_d}" in cast0 and f"إقفال {old_d}" in cast0, "the old night is what the page shows first"
            assert f"بعد إقفال {old_d}" in fc0
            # the next night lands: new daily files and a newer signals file, then the refresh button
            srv.over = {"jumpcast.json": jc, "forecast.json": fc, "signals.json": dict(sig, generated_at="2099-01-01T00:00:00Z")}
            page.evaluate("go('dash')")
            page.click("#rf")
            page.wait_for_timeout(2500)
            cast1, fc1 = _text(page, "cast"), _text(page, "fc")
            assert page.evaluate("window.__same_page") == marks, "the page reloaded"
            assert f"للجلسة الجاية: {next_d}" in cast1 and f"إقفال {new_d}" in cast1
            assert f"بعد إقفال {new_d}" in fc1 and f"بعد إقفال {old_d}" not in fc1
            assert not errors, errors
            b.close()
    finally:
        srv.close()
