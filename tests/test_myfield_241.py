"""2.41.0: فيلدي through the session (open, now/close, a point per run)."""
from engine import myfield


def _st():
    return {"today": {"date": "2026-12-21", "main": {"s": "CSAG.CA"}, "backup": {"s": "ELKA.CA"}}}


def _q(day, at, p, o=10.0):
    return {"price": p, "open": o, "high": max(o, p) + 0.1, "low": min(o, p) - 0.1, "prev_close": 9.9,
            "day": day, "at": f"{day}T{at}+02:00"}


def test_track_starts_at_open_and_adds_a_point_per_run():
    st = _st()
    myfield.track(st, {"CSAG.CA": _q("2026-12-22", "10:30", 10.2), "ELKA.CA": _q("2026-12-22", "10:30", 5.0, 5.1)})
    it = st["intraday"]
    assert it["date"] == "2026-12-22" and it["for"] == "2026-12-21"
    assert it["CSAG.CA"]["pts"] == [["10:00", 10.0], ["10:30", 10.2]]
    assert it["CSAG.CA"]["o"] == 10.0 and it["CSAG.CA"]["c"] == 10.2
    myfield.track(st, {"CSAG.CA": _q("2026-12-22", "10:30", 10.25), "ELKA.CA": _q("2026-12-22", "10:45", 5.05, 5.1)})
    assert st["intraday"]["CSAG.CA"]["pts"] == [["10:00", 10.0], ["10:30", 10.25]]    # same quote time: replaced
    assert [p[0] for p in st["intraday"]["ELKA.CA"]["pts"]] == ["10:00", "10:30", "10:45"]


def test_track_waits_for_a_session_after_the_picks():
    st = _st()
    myfield.track(st, {"CSAG.CA": _q("2026-12-21", "14:30", 10.2), "ELKA.CA": _q("2026-12-21", "14:30", 5.0)})
    assert "intraday" not in st


def test_track_resets_on_a_new_day_and_keeps_the_last_session_after_new_picks():
    st = _st()
    myfield.track(st, {"CSAG.CA": _q("2026-12-22", "14:30", 10.4), "ELKA.CA": _q("2026-12-22", "14:30", 5.2)})
    st["today"] = {"date": "2026-12-22", "main": {"s": "TAQA.CA"}, "backup": {"s": "CLHO.CA"}}
    myfield.track(st, {"TAQA.CA": _q("2026-12-22", "14:30", 3.0)})   # tonight's picks: nothing yet
    assert st["intraday"]["for"] == "2026-12-21" and st["intraday"]["CSAG.CA"]["c"] == 10.4
    myfield.track(st, {"TAQA.CA": _q("2026-12-23", "10:15", 3.1, 3.0), "CLHO.CA": _q("2026-12-23", "10:15", 7.0)})
    assert st["intraday"]["for"] == "2026-12-22" and "CSAG.CA" not in st["intraday"]


def test_track_caps_points():
    st = _st()
    for i in range(120):
        h, m = divmod(600 + i, 60)
        myfield.track(st, {"CSAG.CA": _q("2026-12-22", f"{h:02d}:{m:02d}", 10 + i / 100)})
    assert len(st["intraday"]["CSAG.CA"]["pts"]) == myfield.MAX_PTS


def test_page_has_the_session_strip_and_chart():
    html = open("docs/index.html", encoding="utf-8").read()
    for k in ("function mfDay(", "function mfPlan(", "data-mfbar", "أول الجلسة", "آخر الجلسة", "mfDay(x.s,", "@keyframes mfgrow"):
        assert k in html


def test_run_tracks_myfield_with_the_quotes():
    src = open("run.py", encoding="utf-8").read()
    assert "myfield.track(mst, quotes)" in src
    assert src.index("myfield.track(mst, quotes)") < src.index("mst = myfield.update(")


def test_page_has_no_drawn_charts_in_myfield_242():
    html = open("docs/index.html", encoding="utf-8").read()
    assert "function mfSpark(" not in html and "function mfRange(" not in html
    assert "e.target.closest('[data-mfbar]')" in html    # tapping the bar doesn't open the stock


def test_every_stock_section_has_the_move_capsule_243():
    html = open("docs/index.html", encoding="utf-8").read()
    assert "function mvPill(" in html and "@keyframes mvgrow" in html
    # forecast rows, tracked forecasts, stocks list, news, who-buys, volume, watch/decision cards, stock sheet, alternatives
    assert html.count("mvPill(") >= 11
