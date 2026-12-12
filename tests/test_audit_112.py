"""1.1.2 review: impossible candles in the research, and stale data counted in trading sessions."""
import datetime as dt

import numpy as np
import pandas as pd

from engine import calendar_egx, shadia
from engine import shady_mind as sm


def _frame(n=300):
    idx = pd.bdate_range("2024-01-01", periods=n)
    c = np.linspace(10, 12, n)
    d = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": np.full(n, 1e6)}, index=idx)
    d.iloc[-5:, d.columns.get_loc("open")] = c[-5:] * 0.95      # the feed's open below the day's own low
    return d


def test_candle_shares_stay_inside_the_range():
    F = sm._features(_frame())
    for f in ("upper_wick", "lower_wick", "close_pos"):
        x = np.asarray(F[f], float)
        x = x[np.isfinite(x)]
        assert x.min() >= 0 and x.max() <= 100, f


def test_impossible_ideas_are_retired_once_and_not_queued():
    st = {"pipeline": [
        {"key": "lower_wick<0|5", "title": "a", "when": [{"f": "lower_wick", "op": "<", "v": 0.0}], "status": "متابعة",
         "check": {"ok": True, "checks": [{"key": "t", "ok": True, "ar": "x"}]}},
        {"key": "close_pos>100|5", "title": "b", "when": [{"f": "close_pos", "op": ">", "v": 100.0}], "status": "جديدة"},
        {"key": "body_pct>1.5|5", "title": "c", "when": [{"f": "body_pct", "op": ">", "v": 1.5}], "status": "متابعة"}]}
    assert shadia.retire_impossible(st, today="2026-12-12") == ["a", "b"]
    a, b, c = st["pipeline"]
    assert a["status"] == b["status"] == "مش ثابتة" and a["bad_data"] and not a["check"]["ok"]
    assert a["check"]["checks"][0]["key"] == "data" and not shadia.cleared(a)
    assert c["status"] == "متابعة"
    assert shadia.retire_impossible(st) == []                 # once
    rec = {"title": "d", "when": [{"f": "upper_wick", "op": "<", "v": 0.0}], "horizon": 5, "n": 10 ** 5, "t": 9, "diff_pct": 1}
    assert shadia.enqueue(st, rec, "2026-12-12") is None


def test_weekend_is_not_stale():
    cal = calendar_egx.Calendar({})
    thu = dt.date(2026, 12, 10)
    assert cal.missed_sessions(thu, dt.datetime(2026, 12, 12, 20, 0)) == 0          # Saturday night
    assert cal.missed_sessions(thu, dt.datetime(2026, 12, 13, 12, 0)) == 0          # Sunday, session still open
    assert cal.missed_sessions(thu, dt.datetime(2026, 12, 13, 16, 0)) == 1          # Sunday after the close
    assert cal.missed_sessions(thu, dt.datetime(2026, 12, 15, 9, 0)) == 2           # Tuesday morning


def test_clean_moves_a_stale_open_inside_the_days_range():
    from engine import data
    idx = pd.to_datetime(["2026-12-06", "2026-12-07", "2026-12-08"])
    d = pd.DataFrame({"Open": [10.0, 10.0, 10.6], "High": [10.2, 10.8, 10.7], "Low": [9.9, 10.4, 10.1],
                      "Close": [10.0, 10.6, 10.2], "Volume": [1, 1, 1]}, index=idx)
    c = data._clean(d)
    assert list(c["open"]) == [10.0, 10.4, 10.6]          # 10.0 was yesterday's close, below the day's 10.4 low
    assert (c["open"] <= c["high"]).all() and (c["open"] >= c["low"]).all()
    assert list(c["high"]) == [10.2, 10.8, 10.7] and list(c["low"]) == [9.9, 10.4, 10.1]
