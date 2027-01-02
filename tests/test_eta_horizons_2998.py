"""2.99.8: the scoreboard's «first verdict» date (engine/scoreboard.py) and the forecast horizon check (tools/selfcheck.py)."""
import datetime as dt
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

import selfcheck  # noqa: E402

from engine import scoreboard  # noqa: E402

HOLIDAYS = {dt.date(2027, 1, 7)}


def is_td(d):
    d = d if isinstance(d, dt.date) else dt.date.fromisoformat(str(d)[:10])
    return d.weekday() in (6, 0, 1, 2, 3) and d not in HOLIDAYS


def _days(judged, pending):
    return [{"date": x, "done": True} for x in judged] + [{"date": x} for x in pending]


def test_verdict_day_books_one_a_session_and_judges_the_next():
    # 15 judged, 31 Dec pending: 4 more nights (3-6 Jan) are booked, the 20th is judged after the next session.
    # 7 Jan is a holiday and 8-9 Jan the weekend, so the verdict comes after Sunday 10 Jan.
    days = _days([f"2026-12-{k:02d}" for k in range(1, 16)], ["2026-12-31"])
    assert scoreboard.verdict_day(days, 20, is_td) == (dt.date(2027, 1, 10), 5)


def test_verdict_day_inside_the_pending_nights_and_when_done():
    days = _days(["2026-12-01"], ["2026-12-29", "2026-12-30", "2026-12-31"])
    assert scoreboard.verdict_day(days, 2, is_td) == (dt.date(2026, 12, 30), 1)   # 29 Dec is judged after 30 Dec
    assert scoreboard.verdict_day(_days(["2026-12-01"] * 20, []), 20, is_td) is None
    assert scoreboard.verdict_day([], 20, is_td) is None
    void = [{"date": "2026-12-31", "void": "x"}]
    assert scoreboard.verdict_day(void, 20, is_td) is None


def test_scoreboard_row_shows_the_date_only_while_early():
    jc = {"live": {"days": 15, "hit_pct": 5.0, "expected_pct": 11.0},
          "days": _days([f"2026-12-{k:02d}" for k in range(1, 16)], ["2026-12-31"])}
    b = scoreboard.build({}, {}, jc, {}, is_td=is_td)
    r = {x["key"]: x for x in b["rows"]}["jumpcast"]
    assert r["eta"] == "2027-01-10" and "الأحد 10 يناير" in r["eta_ar"] and "5 ليالي" in r["eta_ar"]
    jc["live"]["days"] = 25
    jc["days"] = _days([f"2026-12-{k:02d}" for k in range(1, 26)], ["2026-12-31"])
    r = {x["key"]: x for x in scoreboard.build({}, {}, jc, {}, is_td=is_td)["rows"]}["jumpcast"]
    assert "eta" not in r


class Rep:
    def __init__(self):
        self.e = []

    def err(self, area, msg):
        self.e.append(msg)

    def warn(self, area, msg):
        pass


def test_forecast_horizons_judged_on_time():
    last = dt.date(2026, 12, 31)
    ok = {"days": [{"date": "2026-12-24", "h1_done": True, "h5_done": True},      # 5 sessions gone: both due
                   {"date": "2026-12-27", "h1_done": True},                       # 4 gone: h5 not due yet
                   {"date": "2026-12-31"}]}
    r = Rep()
    selfcheck.check_horizons(ok, r, last, is_td)
    assert r.e == []
    early = {"days": [{"date": "2026-12-28", "h1_done": True, "h5_done": True}]}   # h5 after 3 sessions
    r = Rep()
    selfcheck.check_horizons(early, r, last, is_td)
    assert any("judged after 3" in m for m in r.e)
    late = {"days": [{"date": "2026-12-27"}, {"date": "2026-12-27"}]}            # h1 open 4 sessions later, booked twice
    r = Rep()
    selfcheck.check_horizons(late, r, last, is_td)
    assert any("1-session forecast still not judged" in m for m in r.e) and any("booked 2 times" in m for m in r.e)


def test_page_shows_the_first_verdict_line():
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    i = html.index("function renderBoard(")
    assert "r.eta_ar" in html[i:i + 4000] and "esc(r.eta_ar)" in html[i:i + 4000]
