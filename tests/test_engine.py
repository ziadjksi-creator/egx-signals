import sys, os, json, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from engine import indicators as ind, strategy, backtest, data


def _trend(n=200, step=0.003, start=10.0):
    close = start * np.exp(np.arange(n) * step)
    idx = pd.bdate_range(end="2026-12-08", periods=n)
    return pd.DataFrame({"open": close, "high": close * 1.004, "low": close * 0.996, "close": close,
                         "volume": np.full(n, 1e6)}, index=idx)


def test_rsi_extremes():
    assert ind.rsi(pd.Series(np.arange(1, 60, dtype=float))).iloc[-1] == 100
    assert ind.rsi(pd.Series(np.arange(60, 1, -1, dtype=float))).iloc[-1] < 1


def test_rsi_matches_wilder_reference():
    c = pd.Series([44.34,44.09,44.15,43.61,44.33,44.83,45.10,45.42,45.84,46.08,45.89,46.03,45.61,46.28,46.28,46.00,46.03,46.41,46.22,45.64])
    r = ind.rsi(c).round(2).tolist()[14:]
    ref = [70.46, 66.25, 66.48, 69.35, 66.29, 57.92]  # independent Wilder reference (SMA-seeded)
    assert max(abs(a - b) for a, b in zip(r, ref)) < 0.05, r


def test_regime_detection():
    assert strategy.market_regime(_trend(step=0.003)) == "bull"
    assert strategy.market_regime(_trend(step=-0.003)) == "bear"
    assert strategy.market_regime(None) == "unknown"
    assert strategy.market_regime(_trend(n=30)) == "unknown"  # not enough bars for SMA50


def test_bear_regime_downgrades_score():
    stock = data.synthetic("AAA", seed=3)
    s_bull = strategy.analyse("A", stock, _trend(len(stock), 0.003))
    s_bear = strategy.analyse("A", stock, _trend(len(stock), -0.003))
    assert s_bear.regime == "bear" and s_bull.regime == "bull"
    raw = sum(strategy.WEIGHTS[k] * s_bear.parts[k] for k in strategy.WEIGHTS)
    assert s_bear.score <= raw * 0.8 + 0.01


def test_relative_strength_orders_correctly():
    stock = _trend(200, 0.003)
    a = strategy._rel_strength(stock["close"], _trend(200, -0.001))
    b = strategy._rel_strength(stock["close"], _trend(200, 0.006))
    assert a > 0.5 > b


def test_backtest_scores_equal_live_analysis():
    """The backtest must score each day exactly as the live app would have on that day."""
    df, idx = data.synthetic("EQ.CA", n=180, seed=5), data.synthetic("IDX", n=180, seed=7)
    allsig = dict(strategy.signals_all_days("EQ.CA", df, idx))
    for i in (59, 75, 110, 150, 179):
        live = strategy.analyse("EQ.CA", df.iloc[: i + 1], idx.loc[: df.index[i]])
        bt = allsig[i]
        assert (live is None) == (bt is None), i
        if live:
            assert abs(live.score - bt.score) < 1e-9 and live.regime == bt.regime, i
            assert abs(live.stop - bt.stop) < 1e-9 and abs(live.target - bt.target) < 1e-9, i
    # also without index data
    allsig = dict(strategy.signals_all_days("EQ.CA", df, None))
    live = strategy.analyse("EQ.CA", df.iloc[:121], None)
    assert abs(live.score - allsig[120].score) < 1e-9


def test_simulate_gap_down_fills_at_open():
    idx = pd.bdate_range(end="2026-12-08", periods=5)
    df = pd.DataFrame({"open": [10, 10, 8, 8, 8], "high": [10, 10.2, 8.1, 8, 8], "low": [10, 9.9, 7.9, 8, 8],
                       "close": [10, 10, 8, 8, 8], "volume": [1.0] * 5}, index=idx, dtype=float)
    sig = strategy.Signal("X", 70, 10, 9.5, 11, gain_pct=10, risk_pct=5, rr=2, net_gain_pct=9.8)
    ret, j = backtest.simulate(df, 0, sig, max_hold=3, fee=0)
    assert j == 2 and abs(ret + 20.0) < 1e-9  # opened at 8, below the 9.5 stop -> real loss is -20%


def test_simulate_target_and_timeout():
    idx = pd.bdate_range(end="2026-12-08", periods=6)
    up = pd.DataFrame({"open": [10, 10, 10.2, 10.4, 10.6, 10.8], "high": [10, 10.3, 11.2, 10.5, 10.7, 10.9],
                       "low": [10, 9.8, 10.1, 10.3, 10.5, 10.7], "close": [10, 10.2, 10.4, 10.6, 10.8, 10.9],
                       "volume": [1.0] * 6}, index=idx, dtype=float)
    sig = strategy.Signal("X", 70, 10, 9.5, 11, gain_pct=10, risk_pct=5, rr=2, net_gain_pct=9.8)
    ret, j = backtest.simulate(up, 0, sig, max_hold=4, fee=0.1)
    assert j == 2 and abs(ret - (10 - 0.2)) < 1e-9
    flat = up.copy(); flat["high"] = flat["close"] + 0.05
    ret, j = backtest.simulate(flat, 0, sig, max_hold=3, fee=0)
    assert j == 3 and abs(ret - 6.0) < 1e-9  # exits at close of day 3: 10.6 vs entry 10


def test_equal_weight_index():
    ix = data.equal_weight_index({"A": _trend(100, 0.01), "B": _trend(100, -0.01)})
    assert abs(ix["close"].iloc[-1] / ix["close"].iloc[0] - 1) < 0.02


def test_score_bounds_and_sizing():
    idx = data.synthetic("I", seed=99)
    sig = [strategy.analyse(f"S{i}", data.synthetic(f"S{i}", seed=i), idx) for i in range(30)]
    assert all(0 <= s.score <= 100 for s in sig)
    picks, _ = strategy.decide(sig, capital=100, min_score=20, min_net=0.0, min_rr=0.5)
    assert sum(p.cost for p in picks) <= 100 and all(p.shares >= 1 for p in picks)


def test_backtest_universe_runs():
    dfs = {f"S{i}": data.synthetic(f"S{i}", seed=i) for i in range(6)}
    res = backtest.run_universe(dfs, data.synthetic("I", seed=99), min_score=45)
    assert {"strategy", "baseline_every_day", "edge_pct_per_trade", "period"} <= set(res)
    assert res["baseline_every_day"]["n"] > 1000


def test_pipeline_end_to_end_offline():
    import run, backtest_run
    with tempfile.TemporaryDirectory() as tmp:
        out = run.main("synthetic", capital=100, out_dir=tmp)
        saved = json.load(open(os.path.join(tmp, "signals.json"), encoding="utf-8"))
        v = open(os.path.join(ROOT, "VERSION")).read().strip()
        assert saved["version"] == v and saved["universe_size"] == len(data.DEFAULT_SYMBOLS)
        assert len(saved["candidates"]) == 6 and saved["regime"] in ("bull", "bear", "neutral")
        bt = backtest_run.main("synthetic", out_dir=tmp)
        assert json.load(open(os.path.join(tmp, "backtest.json"), encoding="utf-8"))["verdict_ar"]


def test_ui_version_matches_engine():
    v = open(os.path.join(ROOT, "VERSION")).read().strip()
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    assert f"const UI_VERSION='{v}'" in html


def test_validated_flag_from_backtest():
    import run
    with tempfile.TemporaryDirectory() as tmp:
        assert run.strategy_validated(tmp) == (False, None)
        good = {"edge_pct_per_trade": 0.4, "edge_t": 2.5, "strategy": {"n": 120}}
        json.dump(good, open(os.path.join(tmp, "backtest.json"), "w"))
        assert run.strategy_validated(tmp) == (True, 0.4)
        json.dump(dict(good, edge_t=0.9), open(os.path.join(tmp, "backtest.json"), "w"))
        assert run.strategy_validated(tmp)[0] is False
        out = run.main("synthetic", capital=100, out_dir=tmp)
        assert out["validated"] is False


if __name__ == "__main__":
    failed = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception as e:
                failed += 1; print("FAIL", n, repr(e))
    sys.exit(1 if failed else 0)
