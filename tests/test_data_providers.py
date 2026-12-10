import datetime as dt
import io
import json
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from engine import data, tvhist  # noqa: E402


def _tv(monkeypatch, rows):
    seen = {}

    def fake(req, timeout=0):
        seen["body"] = json.loads(req.data)
        return io.BytesIO(json.dumps({"data": rows}).encode())
    monkeypatch.setattr("urllib.request.urlopen", fake)
    return seen


def _ts(day, hh=10):
    return int(pd.Timestamp(f"{day} {hh}:00", tz="Africa/Cairo").tz_convert("UTC").timestamp())


# ---------- cleaning / calendar ----------
def test_clean_fixes_zero_prices_dupes_tz_and_order():
    idx = pd.to_datetime(["2026-12-02 10:00", "2026-12-01 10:00", "2026-12-01 15:00", "2026-12-03 10:00"]).tz_localize("UTC")
    d = pd.DataFrame({"Open": [0, 5, 5, 5], "High": [6, 6, 6, 6], "Low": [4, 4, 4, 4], "Close": [5, 5, 6, np.nan],
                      "Volume": [np.nan, 1, 2, 3]}, index=idx)
    out = data._clean(d)
    assert list(out.index.strftime("%Y-%m-%d")) == ["2026-12-01", "2026-12-02"]
    assert out.index.tz is None and out["close"].iloc[0] == 6          # the later duplicate wins
    assert out["open"].iloc[1] == 5 and out["volume"].iloc[1] == 0     # open 0 -> close, volume NaN -> 0


def test_egx_calendar_rejects_weekend_heavy_histories():
    sun_thu = pd.bdate_range("2026-01-04", periods=5) - pd.Timedelta(days=1)  # Sun..Thu
    assert data.egx_calendar(pd.date_range("2026-11-29", periods=5))            # Sun..Thu
    assert not data.egx_calendar(pd.date_range("2026-12-04", periods=10))       # many Fri/Sat
    assert not data.egx_calendar(pd.DatetimeIndex([])) and len(sun_thu) == 5


# ---------- TradingView scanner ----------
def test_tradingview_live_keeps_only_todays_session(monkeypatch):
    day = dt.date(2026, 12, 10)
    rows = [{"s": "EGX:HRHO", "d": [10, 11, 9, 10.5, 1000, _ts("2026-12-10"), _ts("2026-12-10", 12)]},
            {"s": "EGX:OLD", "d": [10, 11, 9, 10.5, 1000, _ts("2026-12-09"), None]},
            {"s": "EGX:BAD", "d": [None, 11, 9, 10.5, 1000, _ts("2026-12-10"), None]}]
    seen = _tv(monkeypatch, rows)
    out = data.tradingview_live(["HRHO.CA", "OLD.CA", "BAD.CA"], day)
    assert set(out) == {"HRHO.CA"} and out["HRHO.CA"]["high"] == 11 and out["HRHO.CA"]["source"] == "tradingview"
    assert seen["body"]["symbols"]["tickers"][0] == "EGX:HRHO"
    assert data.tradingview_live([], day) == {}


def test_tradingview_quotes_and_prev_close(monkeypatch):
    rows = [{"s": "EGX:HRHO", "d": [21.0, 5.0, 20, 22, 19, 5000, _ts("2026-12-10"), None]},
            {"s": "EGX:ZERO", "d": [0, 1, 1, 1, 1, 1, None, None]}]
    _tv(monkeypatch, rows)
    q = data.tradingview_quotes(["HRHO.CA", "ZERO.CA"])
    assert list(q) == ["HRHO.CA"] and q["HRHO.CA"]["prev_close"] == 20.0 and q["HRHO.CA"]["day"] == "2026-12-10"


def test_tradingview_profiles_column_and_dividends(monkeypatch):
    row = ["Hrho", "Finance", "Broker", 1_800_000_000, None, 8.123456, None, None, None, None, None]
    _tv(monkeypatch, [{"s": "EGX:HRHO", "d": row}])
    p = data.tradingview_profiles()["HRHO.CA"]
    assert p["sector"] == "Finance" and p["price_earnings_ttm"] == 8.123 and "return_on_equity" not in p
    assert p["earnings_release_next_date"].startswith("20")
    _tv(monkeypatch, [{"s": "EGX:A", "d": [1.23456]}, {"s": "EGX:B", "d": ["x"]}])
    assert data.tradingview_column("x") == {"A.CA": 1.235}
    _tv(monkeypatch, [{"s": "EGX:A", "d": [1_800_000_000, 0.5]}, {"s": "EGX:B", "d": [None, 1]}])
    dv = data.tradingview_dividends()
    assert list(dv) == ["A.CA"] and dv["A.CA"]["amount"] == 0.5


# ---------- live bar / index ----------
def test_with_live_bar_appends_only_when_needed():
    df = data.synthetic("X", n=100)
    day = df.index[-1].date() + dt.timedelta(days=1)
    bar = {"open": 1, "high": 2, "low": 1, "close": 2, "volume": 5}
    assert len(data.with_live_bar(df, day, bar)) == 101
    assert len(data.with_live_bar(df, df.index[-1].date(), bar)) == 100   # daily history already has the day
    assert len(data.with_live_bar(df, day, None)) == 100
    assert len(data.with_live_bar(df, day, dict(bar, close=0))) == 100


def test_equal_weight_index_averages_returns():
    a = pd.DataFrame({"close": [10, 11, 12.1]}, index=pd.date_range("2026-12-01", periods=3))
    b = pd.DataFrame({"close": [20, 20, 20]}, index=a.index)
    ix = data.equal_weight_index({"a": a, "b": b})
    assert ix["close"].iloc[0] == 1000 and abs(ix["close"].iloc[1] - 1050) < 1e-6


# ---------- yahoo() ----------
def test_yahoo_records_dividends_and_rejects_empty(monkeypatch):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    d = data.synthetic("Y", n=80).rename(columns=str.title)
    d["Dividends"] = 0.0
    d.iloc[10, d.columns.get_loc("Dividends")] = 1.5
    tk = types.SimpleNamespace(history=lambda **k: d)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda s: tk))
    data.DIVIDENDS.clear()
    out = data.yahoo("Y.CA", "1y")
    assert len(out) == 80 and data.DIVIDENDS["Y.CA"][0][1] == 1.5
    tk2 = types.SimpleNamespace(history=lambda **k: pd.DataFrame())
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda s: tk2))
    with pytest.raises(ValueError):
        data.yahoo("Z.CA")


# ---------- cache ----------
def test_cache_roundtrip_expiry_and_foreign_calendar(tmp_path):
    d = data.synthetic("C", n=100)
    d.index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=100)
    d = d[d.index.day_of_week < 4]  # Mon-Thu only: a valid EGX week
    data._cache_save(str(tmp_path), "C.CA", d, src="yahoo")
    assert data._cache_src(str(tmp_path), "C.CA") == "yahoo" and len(data._cache_load(str(tmp_path), "C.CA")) == len(d)
    assert data._cache_load(str(tmp_path), "NOPE.CA") is None and data._cache_src(str(tmp_path), "NOPE.CA") is None
    old = d.copy()
    old.index = old.index - pd.Timedelta(days=60)
    data._cache_save(str(tmp_path), "OLD.CA", old)
    assert data._cache_load(str(tmp_path), "OLD.CA") is None            # too old: stock stopped trading
    fri = data.synthetic("F", n=100)
    fri.index = pd.date_range(end=pd.Timestamp.now().normalize(), periods=100)  # includes Fri/Sat
    data._cache_save(str(tmp_path), "F.CA", fri)
    assert data._cache_load(str(tmp_path), "F.CA") is None


# ---------- fetch_universe fallbacks ----------
def test_fetch_universe_synthetic_and_equal_weight_fallback():
    dfs, ix, src, err = data.fetch_universe("synthetic", "1y", symbols=["A.CA", "B.CA"])
    assert len(dfs) == 2 and src == "synthetic" and not err
    dfs, ix, src, _ = data.fetch_universe("synthetic", "1y", symbols=["A.CA"], with_index=False)
    assert ix is None and src == "none"


def test_fetch_universe_yahoo_failure_uses_tradingview_then_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    good = data.synthetic("G", n=300)
    good.index = pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=3), periods=300)
    good = good[good.index.day_of_week < 4]  # a valid EGX week (no Fridays), or the cache rejects it

    def fake_yahoo(s, period="1y"):
        if s == "OK.CA":
            return good
        raise ValueError("no data")
    monkeypatch.setattr(data, "yahoo", fake_yahoo)
    monkeypatch.setattr(tvhist, "history", lambda s, bars=0: good if s == "TV.CA" else None)
    dfs, ix, src, err = data.fetch_universe("yahoo", "1y", symbols=["OK.CA", "TV.CA", "DEAD.CA"],
                                            with_index=True, cache_dir=str(tmp_path))
    assert set(dfs) == {"OK.CA", "TV.CA"} and any("TV.CA: from TradingView" in e for e in err)
    assert any(e.startswith("DEAD.CA: no data") for e in err)
    assert src in ("none", "equal-weight universe") or ix is not None
    # next run Yahoo is down for OK.CA too: the cached copy keeps the stock in
    monkeypatch.setattr(data, "yahoo", lambda s, period="1y": (_ for _ in ()).throw(ValueError("down")))
    monkeypatch.setattr(tvhist, "history", lambda s, bars=0: None)
    dfs2, _, _, err2 = data.fetch_universe("yahoo", "1y", symbols=["OK.CA"], with_index=False, cache_dir=str(tmp_path))
    assert "OK.CA" in dfs2 and any("from cache" in e for e in err2)
