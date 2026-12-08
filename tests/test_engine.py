import sys, os, json, tempfile
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd
from engine import indicators as ind, strategy, backtest, data, features, knowledge
from engine.agents import Executive


def _trend(n=200, step=0.003, start=10.0):
    close = start * np.exp(np.arange(n) * step)
    idx = pd.bdate_range(end="2026-12-08", periods=n)
    return pd.DataFrame({"open": close, "high": close * 1.004, "low": close * 0.996, "close": close,
                         "volume": np.full(n, 1e6)}, index=idx)


def _path(points, start_flat=40):
    """Piecewise-linear closes through (bars, price) legs; open = previous close; highs/lows +-0.5%."""
    c = [points[0][1]] * start_flat
    for bars, price in points[1:]:
        c += list(np.linspace(c[-1], price, bars + 1)[1:])
    c = np.array(c)
    o = np.r_[c[0], c[:-1]]
    idx = pd.bdate_range(end="2026-12-08", periods=len(c))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.005, "low": np.minimum(o, c) * 0.995,
                         "close": c, "volume": np.full(len(c), 1e6)}, index=idx)


# ---------- indicators ----------
def test_rsi_extremes():
    assert ind.rsi(pd.Series(np.arange(1, 60, dtype=float))).iloc[-1] == 100
    assert ind.rsi(pd.Series(np.arange(60, 1, -1, dtype=float))).iloc[-1] < 1


def test_rsi_matches_wilder_reference():
    c = pd.Series([44.34,44.09,44.15,43.61,44.33,44.83,45.10,45.42,45.84,46.08,45.89,46.03,45.61,46.28,46.28,46.00,46.03,46.41,46.22,45.64])
    r = ind.rsi(c).round(2).tolist()[14:]
    ref = [70.46, 66.25, 66.48, 69.35, 66.29, 57.92]
    assert max(abs(a - b) for a, b in zip(r, ref)) < 0.05, r


def test_ichimoku_cloud_uses_values_from_26_bars_ago():
    df = _trend(120)
    t, k, a, b = ind.ichimoku(df)
    assert abs(a.iloc[100] - (t.iloc[74] + k.iloc[74]) / 2) < 1e-12


# ---------- the key property: nothing looks into the future ----------
def test_all_patterns_and_indicators_have_no_lookahead():
    df = data.synthetic("CAUSAL.CA", n=650, seed=11, drift=0.0008)
    d, F, _, _ = features.compute(df)
    assert len(F) == len(features.NAMES) == 63
    for i in (260, 333, 420, 517, 649):
        d2, F2, _, _ = features.compute(df.iloc[: i + 1])
        for k in F:
            assert bool(F[k][i]) == bool(F2[k][-1]), (i, k)
        for col in d.columns:
            a, b = d[col].iloc[i], d2[col].iloc[-1]
            assert (pd.isna(a) and pd.isna(b)) or abs(a - b) <= 1e-9 * max(1, abs(a)), (i, col)


# ---------- patterns detect what they should ----------
def test_candles_engulfing_and_hammer():
    idx = pd.bdate_range(end="2026-12-08", periods=30)
    c = np.linspace(20, 15, 30)
    o = c + 0.1
    h, l = np.maximum(o, c) + 0.05, np.minimum(o, c) - 0.05
    o[-1], c[-1], h[-1], l[-1] = c[-2] - 0.1, o[-2] + 0.3, o[-2] + 0.35, c[-2] - 0.15  # engulfs yesterday
    f = features.candles.candle_flags(pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 1e6}, index=idx))
    assert f["bullish_engulfing"][-1] and not f["bearish_engulfing"][-1]
    o2, c2, h2, l2 = o.copy(), c.copy(), h.copy(), l.copy()
    o2[-1], c2[-1], h2[-1], l2[-1] = 15.0, 15.1, 15.11, 14.5  # long lower shadow, small body at the top
    f2 = features.candles.candle_flags(pd.DataFrame({"open": o2, "high": h2, "low": l2, "close": c2, "volume": 1e6}, index=idx))
    assert f2["hammer"][-1]


def test_double_bottom_fires_on_breakout_day_only():
    df = _path([(0, 100), (20, 80), (15, 90), (15, 80.5), (15, 93)])
    _, F, _, _ = features.compute(df)
    fired = np.flatnonzero(F["double_bottom"])
    above = np.flatnonzero(df["close"].to_numpy() > 90 * 1.005)
    first = above[above > 60][0]
    assert len(fired) == 1 and fired[0] == first, (fired, first)


def test_pending_entry_point_before_breakout():
    df = _path([(0, 100), (20, 80), (15, 90), (15, 80.5), (9, 87)])  # rising toward the neckline, not broken yet
    _, F, pend, _ = features.compute(df)
    assert not F["double_bottom"].any()
    db = [p for p in pend if p["pattern"] == "double_bottom"]
    assert db and abs(db[0]["trigger"] - 90 * 1.005) < 1e-9


# ---------- strategy / backtest building blocks ----------
def test_regime_and_relative_strength():
    assert strategy.market_regime(_trend(step=0.003)) == "bull"
    assert strategy.market_regime(_trend(step=-0.003)) == "bear"
    assert strategy.market_regime(None) == "unknown"
    s = _trend(200, 0.003)
    assert strategy._rel_strength(s["close"], _trend(200, -0.001)) > 0.5 > strategy._rel_strength(s["close"], _trend(200, 0.006))


def test_simulate_gap_down_fills_at_open():
    idx = pd.bdate_range(end="2026-12-08", periods=5)
    df = pd.DataFrame({"open": [10, 10, 8, 8, 8], "high": [10, 10.2, 8.1, 8, 8], "low": [10, 9.9, 7.9, 8, 8],
                       "close": [10, 10, 8, 8, 8], "volume": [1.0] * 5}, index=idx, dtype=float)
    sig = strategy.Signal("X", 70, 10, 9.5, 11, gain_pct=10, risk_pct=5, rr=2, net_gain_pct=9.8)
    ret, j = backtest.simulate(df, 0, sig, max_hold=3, fee=0)
    assert j == 2 and abs(ret + 20.0) < 1e-9


def test_simulate_target_and_timeout():
    idx = pd.bdate_range(end="2026-12-08", periods=6)
    up = pd.DataFrame({"open": [10, 10, 10.2, 10.4, 10.6, 10.8], "high": [10, 10.3, 11.2, 10.5, 10.7, 10.9],
                       "low": [10, 9.8, 10.1, 10.3, 10.5, 10.7], "close": [10, 10.2, 10.4, 10.6, 10.8, 10.9],
                       "volume": [1.0] * 6}, index=idx, dtype=float)
    sig = strategy.Signal("X", 70, 10, 9.5, 11, gain_pct=10, risk_pct=5, rr=2, net_gain_pct=9.8)
    ret, j = backtest.simulate(up, 0, sig, max_hold=4, fee=0.1)
    assert j == 2 and abs(ret - 9.8) < 1e-9
    flat = up.copy(); flat["high"] = flat["close"] + 0.05
    ret, j = backtest.simulate(flat, 0, sig, max_hold=3, fee=0)
    assert j == 3 and abs(ret - 6.0) < 1e-9


# ---------- knowledge base + system backtest ----------
def _universe(n_stocks=12, bars=900):
    dfs = {f"S{i}.CA": data.synthetic(f"S{i}.CA", n=bars, seed=i) for i in range(n_stocks)}
    stocks = [knowledge.prepare(s, df) for s, df in dfs.items()]
    return stocks, knowledge.market(stocks)


def test_knowledge_base_shape_and_no_false_edges_on_random_data():
    stocks, mkt = _universe()
    kb = knowledge.build_kb(stocks, mkt)
    assert len(kb["patterns"]) == 63 and kb["baseline"]["is"]["n"] > 1000
    assert not any(p["validated"] for p in kb["patterns"] if p["direction"] > 0)


def test_system_backtest_runs_when_patterns_are_selected():
    stocks, mkt = _universe()
    kb = knowledge.build_kb(stocks, mkt)
    for p in kb["patterns"]:
        if p["name"] in ("support_bounce", "pullback_ema20", "bb_lower_bounce"):
            p["is_selected"] = True
    res = knowledge.system_backtest(stocks, mkt, kb, n_random=50)
    assert res["trades"] > 10 and 0 <= res["beats_random_pct"] <= 100 and "total_return_pct" in res
    by_sym = {st["sym"]: st for st in stocks}
    for t in res["recent_trades"]:  # every trade respected the live entry rule (no chasing gaps)
        st = by_sym[t["symbol"]]; i = int(np.flatnonzero(st["dates"] == pd.Timestamp(t["date"]))[0])
        assert st["open"][i + 1] <= st["close"][i] * 1.015 + 1e-12
    assert knowledge.system_backtest(stocks, mkt, kb, n_random=10, gap_rule=False)["entry_rule"] == "always enter at open"


def test_bearish_market_decisions_serialize():
    """Regression: numpy bools from a bearish-market gate must still write to JSON."""
    import run
    base = {"risk_pct": 4.0, "rr": 1.67, "patterns_ar": ["x"], "entry": 10.0, "stop": 9.4, "target": 11.0, "symbol": "A.CA"}
    scout = {"market": {"regime": "bear", "breadth50": np.float64(20.0)}, "stocks": {"A.CA": {"bear_recent": []}}}
    out = Executive().run({"setups": [base]}, scout, 100, False)
    json.dumps(out, default=run._jsonable)
    assert out["gate_closed"] is True


# ---------- agents ----------
def test_executive_gate_veto_and_sizing():
    base = {"risk_pct": 4.0, "rr": 1.67, "patterns_ar": ["x"], "entry": 10.0, "stop": 9.4, "target": 11.0}
    setups = [dict(base, symbol="A.CA"), dict(base, symbol="B.CA"), dict(base, symbol="C.CA", risk_pct=9.0),
              dict(base, symbol="D.CA", entry=80.0)]
    stocks = {s["symbol"]: {"bear_recent": []} for s in setups}
    stocks["B.CA"]["bear_recent"] = ["double_top"]
    scout = {"market": {"regime": "bull", "breadth50": 60.0}, "stocks": stocks}
    out = Executive().run({"setups": setups}, scout, 100, False)
    act = {d["symbol"]: d["action"] for d in out["decisions"]}
    assert act == {"A.CA": "ادخل", "B.CA": "رفض", "C.CA": "رفض", "D.CA": "راقب"}, act
    assert out["mode"] == "trial"
    assert next(d for d in out["decisions"] if d["symbol"] == "A.CA")["shares"] == 5  # 2 slots of 50 EGP at 10
    scout["market"] = {"regime": "bear", "breadth50": 20.0}
    out = Executive().run({"setups": setups}, scout, 100, True)
    assert out["gate_closed"] and all(d["action"] in ("راقب", "رفض") for d in out["decisions"])


def test_full_pipeline_offline_and_app_contract():
    import run, research_run
    with tempfile.TemporaryDirectory() as tmp:
        research_run.main("synthetic", "5y", out_dir=tmp)
        for f in ("patterns.json", "backtest.json", "universe.json"):
            assert os.path.exists(os.path.join(tmp, f)), f
        run.main("synthetic", capital=1000, out_dir=tmp)
        saved = json.load(open(os.path.join(tmp, "signals.json"), encoding="utf-8"))
        v = open(os.path.join(ROOT, "VERSION")).read().strip()
        assert saved["version"] == v and saved["validated"] is False and saved["mode"] == "trial"
        assert set(saved["agents"]) == {"scout", "analyst", "executive"}
        for w in saved["watchlist"]:  # fields the Android app reads
            assert {"symbol", "entry", "target", "stop"} <= set(w)


def test_validated_flag_reads_research_result():
    import run
    with tempfile.TemporaryDirectory() as tmp:
        assert run.strategy_validated(tmp) is False
        json.dump({"validated": True}, open(os.path.join(tmp, "backtest.json"), "w"))
        assert run.strategy_validated(tmp) is True
        json.dump({"validated": False}, open(os.path.join(tmp, "backtest.json"), "w"))
        assert run.strategy_validated(tmp) is False


def test_ui_version_matches_engine():
    v = open(os.path.join(ROOT, "VERSION")).read().strip()
    html = open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8").read()
    assert f"const UI_VERSION='{v}'" in html


if __name__ == "__main__":
    failed = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception as e:
                failed += 1; print("FAIL", n, repr(e)[:300])
    sys.exit(1 if failed else 0)
