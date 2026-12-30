"""2.99.0: a check that looked at nothing must not pass, and the numbers فيلدي says about a pick must not contradict each other quietly."""
import datetime as dt
import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import run  # noqa: E402
import selfcheck  # noqa: E402
from engine import myfield, think  # noqa: E402

TD = lambda d: (d if isinstance(d, dt.date) else dt.date.fromisoformat(d)).weekday() not in (4, 5)  # noqa: E731
DAYS = pd.to_datetime(["2026-12-28", "2026-12-29", "2026-12-30"])


def fr(*c, days=DAYS):
    return pd.DataFrame({"close": list(map(float, c))}, index=days[:len(c)])


def q(price, prev, day="2026-12-30"):
    return {"price": price, "prev_close": prev, "day": day}


def test_the_evening_before_yahoo_has_its_bar_is_compared_on_the_close_before():
    dfs = {"A.CA": fr(9, 10, 11), "BAD.CA": fr(9, 10, 11), "TV.CA": fr(9, 10, 11)}
    quotes = {"A.CA": q(11, 10), "BAD.CA": q(11, 20), "TV.CA": q(11, 10)}
    r = run.source_check(dfs, quotes, tv_bar=set(dfs), tv_hist={"TV.CA"}, is_td=TD)
    assert (r["compared"], r["of"], r["low"], r["on"], r["last_ok"]) == (2, 2, False, "2026-12-29", "2026-12-29")
    assert [m["symbol"] for m in r["mismatch"]] == ["BAD.CA"]


def test_during_the_session_and_across_a_weekend():
    f = fr(9, 10, days=pd.to_datetime(["2026-12-23", "2026-12-24"]))
    r = run.source_check({"A.CA": f}, {"A.CA": q(10.4, 10, "2026-12-27")}, is_td=TD)
    assert r["compared"] == 1 and not r["mismatch"]
    old = run.source_check({"A.CA": f}, {"A.CA": q(10.4, 10, "2026-12-29")}, is_td=TD, before={"last_ok": "2026-12-23"})
    assert old["compared"] == 0 and old["low"] and old["last_ok"] == "2026-12-23"      # two sessions behind: nothing to hold it against


def test_an_ex_dividend_day_and_tradingview_against_itself_are_not_counted_as_checks():
    r = run.source_check({"A.CA": fr(9, 10)}, {"A.CA": q(9.5, 9.4)}, is_td=TD, exdays={"A.CA": "2026-12-30"})
    assert r["compared"] == 0 and r["mismatch"] == []
    r = run.source_check({"T.CA": fr(9, 10, 11)}, {"T.CA": q(11, 10)}, tv_hist={"T.CA"}, is_td=TD)
    assert r["compared"] == 0 and r["of"] == 0 and r["low"]


def _root(tmp, bar="2026-12-30", sc=None, drop=None):
    (tmp / "docs").mkdir()
    for n in selfcheck.CORE:
        if n != drop:
            (tmp / "docs" / f"{n}.json").write_text(json.dumps({"x": 1}))
    if drop != "signals":
        (tmp / "docs/signals.json").write_text(json.dumps({"bar_date": bar, "health": {"source_check": sc or {}}}))
    return str(tmp)


def test_selfcheck_says_when_it_had_nothing_to_look_at(tmp_path):
    now = dt.datetime(2026, 12, 30, 20, tzinfo=dt.timezone.utc)

    def items(td=TD, **k):
        d = tmp_path / str(len(list(tmp_path.iterdir())))
        d.mkdir()
        rep = selfcheck.Report()
        selfcheck.check_alive(_root(d, **k), rep, now, td)
        return [(x["level"], x["msg"]) for x in rep.items]
    ok = {"compared": 140, "of": 144, "low": False, "last_ok": "2026-12-30"}
    assert items(sc=ok) == [] and items() == []
    assert items(sc=dict(ok, low=True, compared=0))[0][0] == "warn"
    assert items(sc=dict(ok, low=True, compared=0, last_ok="2026-12-24"))[0][0] == "error"
    assert items(sc=ok, bar="2026-12-28")[0][0] == "error"
    assert "myfield" in items(sc=ok, drop="myfield")[0][1] and "calendar" in items(td=None)[0][1]


def test_the_card_says_when_its_own_numbers_do_not_agree():
    t = {"n": 1000, "risk": "mid", "h": {"5": {"up": 45, "bad": 20}, "10": {"avg": 0.1}}}
    x = {"h5": {"up": 58.0, "mid": 0.65}, "beat": 52}
    con = " ".join(myfield.weigh(x, [], t, 1.47, False)["con"])
    assert "مش متفقين" in con and "أقل من تكلفة" in con
    assert myfield.weigh(x, [], t, 1.47, False)["split"] is True
    html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
    assert "mfSplit(s)" in html and "fcConf(v5)" not in html      # the confidence badge knows it too
    t["h"]["5"]["up"] = 52
    con = " ".join(myfield.weigh({"h5": {"up": 58.0, "mid": 2.0}, "beat": 52}, [], t, 1.0, False)["con"])
    assert "مش متفقين" not in con and "أقل من تكلفة" not in con


def test_pair_and_the_record_without_its_best_stock():
    d = pd.bdate_range("2026-06-01", periods=80)
    r = np.random.default_rng(0).normal(0, 0.02, 80)
    F = {"A": pd.DataFrame({"close": np.cumprod(1 + r)}, d), "B": pd.DataFrame({"close": np.cumprod(1 + 2 * r)}, d), "C": pd.DataFrame({"close": np.ones(80)}, d)}
    assert myfield.together(F, "A", "B") > 0.95 and myfield.together(F, "A", "C") is None and myfield.together(F, "A", "Z") is None
    day = lambda s, n: {"main": {"s": s, "f": {"act": "done", "net": n, "mk": 0}}}  # noqa: E731
    R = myfield.fair_record({"days": [day("A", 10), day("A", 8), day("B", 1), day("C", -1)]})["main"]
    assert R["names"] == 3 and R["top"] == "A" and R["less_top"] == 0


def test_stress_finds_the_luck():
    rng = np.random.default_rng(3)
    d = pd.bdate_range("2021-01-01", periods=1100)
    F, sc = {}, {}
    for i in range(30):
        c = 10 * np.cumprod(1 + rng.normal(0.02 if i == 0 else 0, 0.01, len(d)))      # one stock gives all of it
        F[f"S{i}"] = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 5e6}, d)
        sc[f"S{i}"] = pd.Series(rng.normal(0, 1, len(d)) + (1.0 if i == 0 else 0), d)
    s = pd.concat(sc).swaplevel().sort_index()
    s.index.names = ["date", "sym"]
    R = think.stress(F, s)
    b = R["seen"]
    assert b["base"]["x"] > b["less3"]["x"] and b["cost2"]["x"] < b["base"]["x"] and b["single"]["dd"] <= 0
    assert think.stress(F, s) == R and think.stress(F, s[s.index.get_level_values(0) < d[60]]) is None
