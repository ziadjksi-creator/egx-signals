"""2.79.1: one bad price in one small stock must not turn the market's rule. On 27 Dec 2026 it said +3.5% over the average; it was about -2%."""
import numpy as np
import pandas as pd
import pytest

from engine import forecast, myfield, nextday


def _frames(glitch=None, n=60, t=160):
    r, idx, out = np.random.default_rng(4), pd.bdate_range(end="2026-12-28", periods=t), {}
    for k in range(n):
        c = 20 * np.exp(np.cumsum(r.normal(-0.002, 0.01, t)))            # a market that slowly falls
        if glitch and k == 3:
            c[-20:] = c[-20:] * glitch
        out[f"S{k}.CA"] = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1e6}, index=idx)
    return out


@pytest.mark.parametrize("glitch", [14, 100, 0.05])
def test_a_bad_price_changes_nothing(glitch):
    a, b = forecast.market_now(_frames()), forecast.market_now(_frames(glitch))
    assert a["on"] is False and b["on"] is False and abs(a["vs_ma_pct"] - b["vs_ma_pct"]) < 0.2
    assert myfield.falling(_frames(glitch)) is True
    bad = forecast.bad_prices(_frames(glitch))
    assert [x[0] for x in bad] == ["S3.CA"] and abs(bad[0][2]) > 30 and forecast.bad_prices(_frames()) == [] == forecast.bad_prices({})


def test_the_old_average_was_fooled():
    C = nextday._panel(_frames(14), "close")
    mk = (1 + C.pct_change(fill_method=None).mean(axis=1).fillna(0)).cumprod()
    assert mk.iloc[-1] > mk.rolling(50).mean().iloc[-1]                 # what it said on 27 Dec
    assert nextday.moves(C).abs().max().max() <= nextday.MAX_MOVE


def test_a_real_limit_day_still_counts():
    C = pd.DataFrame({"A": [10, 12, 9.6], "B": [10, 10.0, 10.0]}, index=pd.bdate_range("2026-12-01", periods=3))
    assert nextday.moves(C)["A"].round(2).tolist()[1:] == [0.2, -0.2]


def test_the_same_night_may_be_put_right_before_its_session():
    preds = [{"s": f"S{k}.CA", "px": 10.0, "rank": k + 1, "h1": {"lo": -2, "hi": 2, "score": 0.1, "up": 50}, "h5": {"lo": -5, "hi": 5, "up": 50}} for k in range(20)]
    for p in preds:
        p["h1"]["avg"], p["h5"]["avg"] = 0.1, 0.2
    st = forecast.log({}, "2026-12-28", preds, stamp="m1", on=True)
    st = forecast.log(st, "2026-12-28", preds, stamp="m1", on=False)
    assert [d["on"] for d in st["days"]] == [False]


def test_a_price_on_another_scale_stays_out_of_tonight(monkeypatch, tmp_path):
    """2.79.2: ORAS +943%, SEIGA -98%: the live quote is on another scale than the history, so the stock is not in tonight's pool."""
    from engine import data
    idx = pd.date_range(end="2026-12-27", periods=80)
    hist = {s: pd.DataFrame({"open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0, "volume": 1000.0}, index=idx) for s in ("OK.CA", "UP.CA", "DN.CA")}
    monkeypatch.setattr(data, "_cache_load", lambda d, s: hist[s])
    monkeypatch.setattr(data, "tradingview_live", lambda syms, d: {s: {"open": p, "high": p, "low": p, "close": p, "volume": 5000.0} for s, p in (("OK.CA", 11.9), ("UP.CA", 104.3), ("DN.CA", 0.2))})
    out, notes = data.rest_of_market(list(hist), "2026-12-28", "2026-12-24", str(tmp_path))
    last = {s: str(f.index[-1].date()) for s, f in out.items()}
    assert last == {"OK.CA": "2026-12-28", "UP.CA": "2026-12-27", "DN.CA": "2026-12-27"}
    assert sorted(n.split(":")[0] for n in notes) == ["DN.CA", "UP.CA"]
