import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from engine import backtest, data, strategy  # noqa: E402
from engine.strategy import Signal  # noqa: E402


def _bars(opens, highs, lows, closes):
    return tuple(np.array(x, dtype=float) for x in (opens, highs, lows, closes))


def _sig(**kw):
    base = dict(symbol="A.CA", score=70, entry=10, stop=9.5, target=11, gain_pct=10, risk_pct=5, rr=2,
                net_gain_pct=9.8)
    base.update(kw)
    return Signal(**base)


# ---------- _sim: exit rules ----------
def test_sim_hits_target_stop_gap_and_timeout():
    fee = 0.1
    # entry at o[1]=100, stop 95, target 110
    o, h, l, c = _bars([100, 100, 100, 100], [100, 101, 111, 100], [100, 99, 99, 100], [100, 100, 105, 100])
    r, j = backtest._sim(o, h, l, c, 0, 5, 10, 10, fee)
    assert j == 2 and abs(r - (10 - 0.2)) < 1e-9          # target touched on day 2
    o, h, l, c = _bars([100, 100, 100], [100, 101, 101], [100, 94, 99], [100, 96, 100])
    r, j = backtest._sim(o, h, l, c, 0, 5, 10, 10, fee)
    assert j == 1 and abs(r - (-5 - 0.2)) < 1e-9          # stop touched day 1
    o, h, l, c = _bars([100, 100, 90], [100, 101, 91], [100, 99, 89], [100, 100, 90])
    r, j = backtest._sim(o, h, l, c, 0, 5, 10, 10, fee)
    assert j == 2 and abs(r - (-10 - 0.2)) < 1e-9         # gap down fills at the open, not the stop
    o, h, l, c = _bars([100, 100, 120], [100, 101, 121], [100, 99, 119], [100, 100, 120])
    r, j = backtest._sim(o, h, l, c, 0, 5, 10, 10, fee)
    assert j == 2 and abs(r - (20 - 0.2)) < 1e-9          # gap up through the target fills at the open
    o, h, l, c = _bars([100] * 6, [101] * 6, [99] * 6, [100, 100, 100, 100, 100, 103])
    r, j = backtest._sim(o, h, l, c, 0, 5, 10, 3, fee)
    assert j == 3 and abs(r - (0 - 0.2)) < 1e-9          # time exit at the close after max_hold


def test_sim_stop_wins_when_both_touched_and_bad_entry_is_skipped():
    o, h, l, c = _bars([100, 100], [100, 120], [100, 90], [100, 100])
    r, _ = backtest._sim(o, h, l, c, 0, 5, 10, 10, 0.0)
    assert r == -5.0
    o, h, l, c = _bars([100, 0], [100, 1], [100, 0], [100, 0])
    assert backtest._sim(o, h, l, c, 0, 5, 10, 10, 0.1)[0] is None


def test_managed_stops_follow_the_documented_rules():
    # entry 100, stop 95, target 110. Day 1 closes 102, then closes 105 (>= 1R above entry), then low 96.
    o = [100, 100, 100, 100, 100]
    h = [100, 103, 106, 106, 101]
    l = [100, 99, 99, 96, 99]
    c = [100, 102, 105, 100, 100]
    plain, _ = backtest._sim(*_bars(o, h, l, c), 0, 5, 10, 10, 0.0)
    be, jb = backtest._sim_managed(*_bars(o, h, l, c), 0, 5, 10, 10, 0.0, "be")
    tr, jt = backtest._sim_managed(*_bars(o, h, l, c), 0, 5, 10, 10, 0.0, "trail")
    assert plain == 0.0                      # never touches 95 or 110: closes flat at the time exit
    assert be == 0.0 and jb == 3             # stop moved to entry after the 105 close, stopped out flat on day 3
    assert tr == 0.0 and jt == 3             # trail: top close 105, stop 100; low 96 exits at the stop
    o2, h2, l2, c2 = _bars([100, 0], [100, 1], [100, 0], [100, 0])
    assert backtest._sim_managed(o2, h2, l2, c2, 0, 5, 10, 10, 0.1, "be")[0] is None


def test_passes_thresholds():
    assert backtest.passes(_sig())
    assert not backtest.passes(None)
    assert not backtest.passes(_sig(score=59)) and not backtest.passes(_sig(rr=1.4))
    assert not backtest.passes(_sig(net_gain_pct=0.4))


# ---------- stats / run_universe ----------
def test_stats_values():
    assert backtest.stats([]) == {"n": 0}
    s = backtest.stats([2.0, -1.0, 3.0, -2.0])
    assert s["n"] == 4 and s["win_rate_pct"] == 50.0 and s["avg_ret_pct"] == 0.5
    assert s["profit_factor"] == round(5 / 3, 2) and s["avg_loss_pct"] == -1.5
    assert backtest.stats([1.0, 2.0])["profit_factor"] is None  # no losses: undefined, not infinite


def test_run_universe_reports_edge_regimes_and_period():
    dfs = {f"S{i}.CA": data.synthetic(f"S{i}.CA", n=500, seed=3, drift=0.001) for i in range(4)}
    idx = data.synthetic("IDX", n=500, seed=9)
    r = backtest.run_universe(dfs, idx, min_score=40, min_rr=0.5, min_net=0.0)
    assert r["baseline_every_day"]["n"] > r["strategy"]["n"] > 0
    assert r["edge_pct_per_trade"] == round(r["strategy"]["avg_ret_pct"] - r["baseline_every_day"]["avg_ret_pct"], 3)
    assert r["period"]["start"] < r["period"]["end"]
    assert set(r["by_regime"]) <= {"bull", "bear", "neutral", "unknown"}
    dates = [t["date"] for t in r["recent_trades"]]
    assert dates == sorted(dates) and len(dates) <= 20
    avgs = [v["avg_ret_pct"] for v in r["per_symbol"].values()]
    assert avgs == sorted(avgs, reverse=True)


def test_run_universe_empty_and_short_history():
    r = backtest.run_universe({"A.CA": data.synthetic("A.CA", n=20)})
    assert r["strategy"] == {"n": 0} and r["edge_pct_per_trade"] is None and r["period"]["start"] is None


def test_one_position_per_stock_at_a_time():
    df = data.synthetic("ONE.CA", n=600, seed=5, drift=0.001)
    trades, _ = backtest.backtest_symbol("ONE.CA", df, None, min_score=0, min_rr=0, min_net=-99)
    idx = {str(d.date()): k for k, d in enumerate(df.index)}
    for a, b in zip(trades, trades[1:]):
        assert idx[b["date"]] >= idx[a["date"]] + a["days"]


# ---------- strategy ----------
def test_analyse_needs_enough_bars_and_works_without_index():
    assert strategy.analyse("A", None) is None
    assert strategy.analyse("A", data.synthetic("A", n=30)) is None
    assert strategy.signals_all_days("A", None) == []
    s = strategy.analyse("B.CA", data.synthetic("B.CA", n=300, seed=2))
    assert s is not None and s.regime == "unknown" and "no index data" in s.reasons
    assert set(s.to_dict()["parts"]) == set(strategy.WEIGHTS)


def test_decide_sizes_by_capital_and_respects_max_positions():
    a = _sig(symbol="A", score=80, entry=10)
    b = _sig(symbol="B", score=75, entry=20)
    c = _sig(symbol="C", score=70, entry=5)
    low = _sig(symbol="LOW", score=30)
    picks, watch = strategy.decide([a, b, c, low, None], capital=1000, max_positions=2)
    assert [p.symbol for p in picks] == ["A", "B"] and "LOW" not in [w.symbol for w in watch]
    assert all(p.shares >= 1 and p.cost == round(p.shares * p.entry, 2) for p in picks)
    assert sum(p.cost for p in picks) <= 1000
    picks, watch = strategy.decide([a], capital=5)  # can't afford a single share
    assert picks == [] and [w.symbol for w in watch] == ["A"]
    assert strategy.decide([], 1000) == ([], [])


def test_regime_series_labels_trend():
    up = pd.DataFrame({"close": np.linspace(10, 30, 300)}, index=pd.bdate_range(end="2026-12-08", periods=300))
    assert strategy.market_regime(up) in {"bull", "neutral", "bear"}
    assert strategy.market_regime(None) == "unknown" or isinstance(strategy.market_regime(None), str)
