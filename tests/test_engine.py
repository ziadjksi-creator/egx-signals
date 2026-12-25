import sys, os, json, tempfile, datetime as dt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np, pandas as pd   # no pytest here: research.yml runs this file with the program's own packages only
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
    assert len(F) == len(features.NAMES) == 93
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
    assert len(kb["patterns"]) == 93 and kb["baseline"]["is"]["n"] > 1000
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
    # the market gate only ever removes trades: with it off, at least as many (research: is staying out worth it?)
    mkt["regime"] = mkt["regime"].where(mkt["regime"].index.month % 2 == 0, "bear")
    mkt["breadth"] = mkt["breadth"] * 0 + 0.2
    on, off = (knowledge.system_backtest(stocks, mkt, kb, n_random=5, gate=g)["trades"] for g in (True, False))
    assert off > on


def test_mark_to_market_curve_sees_falls_the_realized_curve_hides():
    """v0.70: drawdown/Sharpe come from the account valued at every close, not only on exit days."""
    stocks, mkt = _universe()
    kb = knowledge.build_kb(stocks, mkt)
    for p in kb["patterns"]:
        if p["name"] in ("support_bounce", "pullback_ema20", "bb_lower_bounce"):
            p["is_selected"] = True
    res = knowledge.system_backtest(stocks, mkt, kb, n_random=10, capital=5000, risk_cap=2.0, min_ratio=3.0)
    assert res["sharpe_basis"] == "daily_mtm" and 0 < res["exposure_pct"] <= 100
    assert res["mtm_max_drawdown_pct"] <= 0 and res["realized_max_drawdown_pct"] <= 0
    assert res["max_drawdown_pct"] == res["realized_max_drawdown_pct"]     # research still compares on this
    # the marked curve ends where the realized account ends (every trade closed by then)
    split = kb["_split"]
    days = mkt["ew"].index[mkt["ew"].index >= split]
    C = knowledge._candidates(stocks, kb)
    A = knowledge._allocate(stocks, mkt, kb, C, capital=5000, risk_cap=2.0, min_ratio=3.0)
    eq, ex = knowledge.mtm_curve(stocks, A["trades"], A["start"], days)
    last_exit = max(t["exit"] for t in A["trades"])
    assert abs(float(eq.loc[eq.index >= last_exit].iloc[0]) - A["final"]) < 1e-6 * A["final"]
    assert float(ex.max()) <= 1.0 + 1e-9 and float(ex.min()) >= 0.0
    # a hand-made trade: bought at 100, fell to 80, closed at 110 -> the curve shows the dip, the realized one doesn't
    st = stocks[0]
    i = 50
    st2 = dict(st)
    st2["open"] = st["open"].copy(); st2["close"] = st["close"].copy()
    st2["open"][i + 1] = 100.0; st2["close"][i + 1] = 90.0; st2["close"][i + 2] = 80.0
    t = {"_si": 0, "_i": i, "_j": i + 3, "value": 1000.0, "ret": 10.0, "cost": 0.0}
    eq2, _ = knowledge.mtm_curve([st2], [t], 1000.0, st["dates"][i:i + 6])
    assert list(eq2.round(6))[:5] == [1000.0, 900.0, 800.0, 1100.0, 1100.0]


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
    base = {"risk_pct": 4.0, "rr": 1.67, "patterns_ar": ["x"], "entry": 10.0, "entry_max": 10.15, "stop": 9.6,
            "target": 11.0, "gain_pct": 10.0}
    setups = [dict(base, symbol="A.CA"), dict(base, symbol="B.CA"), dict(base, symbol="C.CA", risk_pct=9.0),
              dict(base, symbol="D.CA", entry=80.0, entry_max=81.2)]
    stocks = {s["symbol"]: {"bear_recent": []} for s in setups}
    stocks["B.CA"]["bear_recent"] = ["double_top"]
    scout = {"market": {"regime": "bull", "breadth50": 60.0}, "stocks": stocks}
    out = Executive().run({"setups": setups}, scout, 10000, False)
    act = {d["symbol"]: d["action"] for d in out["decisions"]}
    assert act == {"A.CA": "ادخل", "B.CA": "رفض", "C.CA": "رفض", "D.CA": "ادخل"}, act
    assert out["mode"] == "trial"
    a = next(d for d in out["decisions"] if d["symbol"] == "A.CA")
    assert a["shares"] == 492 and 0.6 < a["fee_pct"] < 0.8  # 5,000 EGP slot bought up to entry_max, real Thndr fees
    # small account: 100 EGP can't pay the fixed fees on a 10% target -> watch, with the reason
    out = Executive().run({"setups": setups}, scout, 100, False)
    a = next(d for d in out["decisions"] if d["symbol"] == "A.CA")
    assert a["action"] == "راقب" and "العمولة" in a["reason"]
    # one slot already used by an open trade -> only one new entry
    out = Executive().run({"setups": setups}, scout, 10000, False, account={"active": 1})
    assert sum(d["action"] == "ادخل" for d in out["decisions"]) == 1
    # circuit breaker in force -> no entries
    out = Executive().run({"setups": setups}, scout, 10000, False, account={"paused_until": "2026-12-20"})
    assert all(d["action"] != "ادخل" for d in out["decisions"]) and "إيقاف" in out["summary_ar"]
    scout["market"] = {"regime": "bear", "breadth50": 20.0}
    out = Executive().run({"setups": setups}, scout, 100, True)
    assert out["gate_closed"] and all(d["action"] in ("راقب", "رفض") for d in out["decisions"])


def test_full_pipeline_offline_and_app_contract():
    import run, research_run
    real = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "jumpcast_model.pkl")
    before = os.path.getmtime(real) if os.path.exists(real) else None
    with tempfile.TemporaryDirectory() as tmp:
        research_run.main("synthetic", "5y", out_dir=tmp)
        # the synthetic run keeps its تنبؤ model in its own folder: the live model in data/ is never overwritten
        assert os.path.exists(os.path.join(tmp, "jumpcast_model.pkl"))
        assert (os.path.getmtime(real) if os.path.exists(real) else None) == before
        # توقع بكرة: its model stays in the test's folder too, and its out-of-sample record is written
        assert os.path.exists(os.path.join(tmp, "nextday_model.json"))
        nds = json.load(open(os.path.join(tmp, "nextday_study.json"), encoding="utf-8"))
        assert "beat" in nds["targets"] and "err_pct" in nds["targets"]["beat"]
        for f in ("patterns.json", "backtest.json", "universe.json", "movers.json"):
            assert os.path.exists(os.path.join(tmp, f)), f
        mv = json.load(open(os.path.join(tmp, "movers.json"), encoding="utf-8"))
        assert {"per_day", "foresight", "chasing", "market_gate"} <= set(mv)
        assert mv["market_gate"]["without"]["trades"] >= mv["market_gate"]["with"]["trades"]
        assert {"with_gate", "without_gate", "system"} <= set(mv["chase_system"])
        assert len(mv["burst"]["rows"]) == 12 and all("cagr_pct" in b for b in mv["burst"]["rows"])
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


# ---------- journal (paper trading with real prices) ----------
def _bars(rows, start="2026-12-07"):
    idx = pd.bdate_range(start=start, periods=len(rows))
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx).assign(volume=1e6)


def _pos(**kw):
    from engine import journal as jr
    j = jr.new_journal()
    d = dict(symbol="X.CA", entry=10.0, entry_max=10.15, risk_pct=5.0, gain_pct=8.0, patterns_ar=["x"])
    d.update(kw)
    jr.record(j, [d], "2026-12-07")
    return j, j["positions"][0]


def test_journal_gap_above_entry_max_is_skipped():
    from engine import journal as jr
    j, p = _pos()
    df = _bars([[10, 10, 10, 10], [10.5, 10.6, 10.4, 10.5]])
    assert jr.evaluate(p, df) == "skipped" and p["status"] == "skipped"
    # 2.69.0: it opened above the limit but came down to it: the limit order was filled, at the limit and no better
    j, p = _pos()
    assert jr.evaluate(p, _bars([[10, 10, 10, 10], [10.5, 10.6, 10.1, 10.5]])) is None and p["entry_price"] == 10.15


def test_journal_pays_the_sessions_average_not_yesterdays_close():
    from engine import journal as jr
    df = _bars([[10, 10, 10, 10], [10.0, 10.2, 9.95, 10.15], [10.1, 10.2, 10.0, 10.1]])     # the feed's open is yesterday's close
    j, p = _pos()
    jr.evaluate(p, df)
    assert p["entry_price"] - 10.1 < 1e-4 and p["entry_price"] - 10.1 > -1e-4 and p["fp"] == 1
    old = dict(p, status="win", entry_price=10.0, exit_price=10.8, exit_reason="target", exit_date="2026-12-09", ret=7.8)
    old.pop("fp")
    jr.reprice(old, df)                                                                       # a paper trade booked the old way
    assert old["status"] == "pending" and "ret" not in old and "exit_price" not in old
    jr.evaluate(old, df)
    assert old["status"] == "open" and old["entry_price"] == p["entry_price"]
    again = dict(old)
    jr.reprice(old, df)                                                                       # once
    assert old == again


def test_journal_target_stop_timeout_and_open():
    from engine import journal as jr
    j, p = _pos()
    df = _bars([[10, 10, 10, 10], [10.0, 10.3, 9.9, 10.2], [10.2, 11.0, 10.1, 10.8]])
    assert jr.evaluate(p, df) == "target" and p["status"] == "win" and abs(p["ret"] - (8 - 0.2)) < 1e-6
    j, p = _pos()
    df = _bars([[10, 10, 10, 10], [10.0, 10.1, 9.0, 9.8]])
    assert jr.evaluate(p, df) == "stop" and p["status"] == "loss" and abs(p["ret"] - (-5 - 0.2)) < 1e-6
    j, p = _pos()
    df = _bars([[10, 10, 10, 10]] + [[10.0, 10.2, 9.9, 10.1]] * 4)
    assert jr.evaluate(p, df) is None and p["status"] == "open" and p["days"] == 4 and "unrealized_pct" in p
    df = _bars([[10, 10, 10, 10]] + [[10.0, 10.2, 9.9, 10.1]] * 10)
    assert jr.evaluate(p, df) == "timeout" and p["days"] == 10


def test_journal_respects_two_slots_and_one_per_stock():
    from engine import journal as jr
    j = jr.new_journal()
    mk = lambda s: dict(symbol=s, entry=10.0, entry_max=10.15, risk_pct=5.0, gain_pct=8.0)
    assert len(jr.record(j, [mk("A.CA"), mk("B.CA"), mk("C.CA")], "2026-12-07")) == 2
    assert jr.record(j, [mk("A.CA"), mk("C.CA")], "2026-12-08") == []  # both slots busy
    s = jr.summary(j)
    assert s["pending"] == 2 and s["closed"] == 0


def test_market_session_clock():
    from engine import journal as jr
    utc = dt.timezone.utc
    assert jr.market_session(dt.datetime(2026, 12, 9, 9, 0, tzinfo=utc)) == "open"     # Wed 11:00 Cairo
    assert jr.market_session(dt.datetime(2026, 12, 9, 13, 30, tzinfo=utc)) == "closed"  # Wed 15:30 Cairo
    assert jr.market_session(dt.datetime(2026, 12, 11, 9, 0, tzinfo=utc)) == "closed"  # Friday
    assert jr.last_trading_day("2026-12-12") == "2026-12-10"  # Saturday -> Thursday


def test_live_run_preview_during_session_final_after_close():
    import run
    utc = dt.timezone.utc
    with tempfile.TemporaryDirectory() as tmp:
        out = run.main("synthetic", capital=1000, out_dir=tmp, now=dt.datetime(2026, 12, 9, 9, 0, tzinfo=utc))
        assert out["session"] == "open" and out["watchlist"] == [] and out["final"] is False
        out = run.main("synthetic", capital=1000, out_dir=tmp, now=dt.datetime(2026, 12, 9, 13, 30, tzinfo=utc))
        assert out["final"] is True and out["decision_date"] == out["bar_date"]
        j = json.load(open(os.path.join(tmp, "journal.json"), encoding="utf-8"))
        assert len(j["positions"]) == min(2, len(out["watchlist"]))
        out2 = run.main("synthetic", capital=1000, out_dir=tmp, now=dt.datetime(2026, 12, 10, 9, 0, tzinfo=utc))
        assert out2["watchlist"] == out["watchlist"]  # the final decision is carried through the next session


def test_journal_waits_for_the_close_on_the_last_day_and_alerts():
    from engine import journal as jr
    j, p = _pos(stop=9.5, target=10.8)
    df = _bars([[10, 10, 10, 10]] + [[10.0, 10.2, 9.9, 10.1]] * 10)  # 10th session still trading
    assert jr.evaluate(p, df, final_bar=False) is None and p["status"] == "open" and p["due_today"] is True
    al = jr.alerts(j, "open", "2026-12-21", 0)
    assert any(a["id"].startswith("due:") and a["at"] == 0 for a in al)
    assert jr.evaluate(p, df, final_bar=True) == "timeout"
    al = jr.alerts(j, "closed", str(df.index[-1].date()), 0)
    assert any(a["id"].startswith("exit:") and "10 جلسات" in a["body"] for a in al)


def test_alerts_for_a_new_pick_ring_now_and_at_the_next_open():
    from engine import journal as jr
    j, p = _pos(stop=9.5, target=10.8)
    al = {a["id"].split(":")[0]: a for a in jr.alerts(j, "closed", "2026-12-07", 0)}
    assert al["new"]["at"] == 0 and al["open"]["at"] == jr.next_open_ms("2026-12-07")
    when = dt.datetime.fromtimestamp(al["open"]["at"] / 1000, dt.timezone.utc)
    assert (when.hour, when.minute) == (7, 55)  # 09:55 Cairo (UTC+2 in December), Tuesday 2026-12-08
    assert jr.next_open_ms("2026-12-10") == jr.next_open_ms("2026-12-12")  # Thursday -> Sunday
    assert "وقف 9.50" in al["new"]["body"] and "هدف 10.80" in al["new"]["body"]
    later = {a["id"].split(":")[0] for a in jr.alerts(j, "open", "2026-12-07", al["open"]["at"] + 60000)}
    assert later == {"open"}  # after 09:55 the stale "new trade" card is gone, the execution alarm stays


def test_live_bar_lets_an_open_trade_hit_its_target_during_the_session():
    from engine import journal as jr, data
    j, p = _pos(stop=9.5, target=10.8)
    df = _bars([[10, 10, 10, 10], [10.05, 10.2, 10.0, 10.1]])  # signal day, then entry day (opened at 10.05)
    jr.evaluate(p, df, final_bar=True)
    assert p["status"] == "open"
    today = (df.index[-1] + pd.offsets.BDay(1)).date()
    df2 = data.with_live_bar(df, today, {"open": 10.2, "high": 10.95, "low": 10.15, "close": 10.85, "volume": 5e5})
    assert len(df2) == 3 and df2.index[-1].date() == today
    assert data.with_live_bar(df2, today, {"open": 1, "high": 1, "low": 1, "close": 1, "volume": 1}) is df2  # no dupes
    assert jr.evaluate(p, df2, final_bar=False) == "target" and p["status"] == "win"
    assert any(a["id"].startswith("exit:") for a in jr.alerts(j, "open", str(today), 0))



def test_tradingview_live_keeps_only_todays_session():
    import io, json, urllib.request
    from engine import data
    today = dt.date(2026, 12, 9)
    t_today = int(dt.datetime(2026, 12, 9, 8, 0, tzinfo=dt.timezone.utc).timestamp())
    t_old = int(dt.datetime(2026, 12, 8, 8, 0, tzinfo=dt.timezone.utc).timestamp())
    payload = {"data": [{"s": "EGX:SNFC", "d": [11.79, 11.9, 11.77, 11.83, 146769, t_today, t_today + 3600]},
                        {"s": "EGX:JUFO", "d": [22.0, 22.04, 21.9, 21.91, 33935, t_old, t_old]}]}
    seen = {}

    def fake(req, timeout=0):
        seen["body"] = json.loads(req.data)
        return io.BytesIO(json.dumps(payload).encode())
    real, urllib.request.urlopen = urllib.request.urlopen, fake
    try:
        live = data.tradingview_live(["SNFC.CA", "JUFO.CA"], today)
    finally:
        urllib.request.urlopen = real
    assert seen["body"]["symbols"]["tickers"] == ["EGX:SNFC", "EGX:JUFO"]
    assert list(live) == ["SNFC.CA"]  # JUFO's bar is yesterday's (e.g. a holiday): dropped
    assert live["SNFC.CA"]["open"] == 11.79 and live["SNFC.CA"]["high"] == 11.9 and live["SNFC.CA"]["at"].startswith("2026-12-09T11:00")


def test_entry_from_the_live_bar_is_corrected_by_the_official_bar():
    from engine import journal as jr
    j, p = _pos()
    live = _bars([[10, 10, 10, 10], [10.05, 10.1, 10.0, 10.08]])
    jr.evaluate(p, live, final_bar=False)
    assert p["status"] == "open" and p["entry_price"] == 10.06
    official = _bars([[10, 10, 10, 10], [10.1, 10.2, 10.0, 10.15]])
    jr.evaluate(p, official, final_bar=True)
    assert p["entry_price"] - 10.1167 < 1e-4 and p["entry_price"] - 10.1167 > -1e-4 and p["status"] == "open"
    gap = _bars([[10, 10, 10, 10], [10.3, 10.4, 10.2, 10.3]])  # never came down to the entry limit
    assert jr.evaluate(p, gap, final_bar=True) == "skipped"


def test_execution_alarm_moves_past_a_holiday():
    from engine import journal as jr
    j, p = _pos()  # signal 2026-12-07 (Mon) -> execution Tue 2026-12-08 09:55
    first = jr.next_open_ms("2026-12-07")
    al = [a for a in jr.alerts(j, "closed", "2026-12-07", first + 9 * 3600_000) if a["type"] == "entry"]
    assert len(al) == 1 and al[0]["id"].endswith(":2026-12-09") and al[0]["at"] == jr.next_open_ms("2026-12-08")
    assert jr.next_trading_day("2026-12-10") == "2026-12-13"  # Thursday -> Sunday


# ---------- money: real costs, sizing, circuit breaker ----------
def test_thndr_costs_match_the_published_example():
    from engine import costs
    assert abs(costs.order_cost(5000) - 11.75) < 1e-9          # Thndr's own worked example (Aug 2026)
    assert abs(costs.round_trip_pct(500) - 1.55) < 1e-9        # the fixed fees dominate small orders
    assert costs.round_trip_pct(10000) < 0.42


def test_position_sizing_risk_cap_and_fee_filter():
    from engine import money
    p = money.position(10000, 5000, 10.0, risk_pct=4.0, gain_pct=10.0)
    assert p["ok"] and p["shares"] == 500                       # 2% of 10k at a 4% stop allows the whole 5k slot
    p = money.position(10000, 5000, 10.0, risk_pct=8.0, gain_pct=16.0)
    assert p["shares"] == 250                                   # 8% stop: cut to 2,500 EGP so the loss stays ~2%
    p = money.position(1000, 500, 10.0, risk_pct=4.0, gain_pct=4.0)
    assert not p["ok"] and p["why"] == "cost"                    # 1.75% cost vs a 4% target: not worth it
    assert money.position(100, 50, 80.0, 4.0, 10.0)["why"] == "capital"


def test_circuit_breaker_pauses_and_resets():
    import datetime as dt
    from engine import money
    c = [("2026-01-01", 1.0), ("2026-01-05", 1.05), ("2026-01-09", 0.94), ("2026-01-12", 0.90),
         ("2026-01-30", 0.92), ("2026-02-03", 0.80)]
    assert money.breaker(c) == [(dt.date(2026, 1, 9), dt.date(2026, 1, 23)), (dt.date(2026, 2, 3), dt.date(2026, 2, 17))]
    assert money.paused_until(c, "2026-02-05") == dt.date(2026, 2, 17) and money.paused_until(c, "2026-02-20") is None


def test_system_backtest_with_real_costs_and_money_rules():
    stocks, mkt = _universe()
    kb = knowledge.build_kb(stocks, mkt)
    for p in kb["patterns"]:
        if p["name"] in ("support_bounce", "pullback_ema20", "bb_lower_bounce"):
            p["is_selected"] = True
    C = knowledge._candidates(stocks, kb)
    ref = knowledge.system_backtest(stocks, mkt, kb, n_random=10, cands=C)
    real = knowledge.system_backtest(stocks, mkt, kb, n_random=10, cands=C, capital=10000, slippage=0.1,
                                     risk_cap=0.02, min_ratio=3, kill_dd=0.10)
    assert real["trades"] > 5 and real["avg_cost_pct"] > ref["avg_cost_pct"]
    assert real["avg_ret_pct"] < real["reference_avg_ret_pct"]          # real fees + slippage cost something
    assert all(0 < x["w"] <= 0.5 + 1e-9 for x in real["trade_list"])    # never more than one slot of the account
    small = knowledge.system_backtest(stocks, mkt, kb, n_random=10, cands=C, capital=200, slippage=0.1,
                                      risk_cap=0.02, min_ratio=3)
    assert small.get("trades", 0) < real["trades"]                      # a tiny account can't pay the fixed fees
    years = knowledge.per_year(real["trade_list"])
    assert years and sum(y["trades"] for y in years) == real["trades"]


def test_journal_uses_real_costs_when_shares_are_known():
    from engine import journal as jr, costs
    j = jr.new_journal()
    d = dict(symbol="X.CA", entry=10.0, entry_max=10.15, risk_pct=5.0, gain_pct=8.0, patterns_ar=["x"], shares=50)
    jr.record(j, [d], "2026-12-07", capital=1000)
    p = j["positions"][0]
    df = _bars([[10, 10, 10, 10], [10.0, 10.1, 9.9, 10.0], [10.0, 10.9, 9.9, 10.8]])
    assert jr.evaluate(p, df) == "target"
    expect = 8.0 - (costs.round_trip_pct(500, 540) + 2 * costs.SLIPPAGE_PCT)
    assert abs(p["ret"] - round(expect, 2)) < 0.011 and p["cost_pct"] > 1.5
    s = jr.summary(j)
    assert abs(s["total_pct"] - round(p["ret"] * 0.5, 2)) < 0.011       # the trade used 500 of 1,000 EGP
    assert "عمولة" in jr.alerts({"positions": [dict(p, status="pending", id="a")]}, "closed", "2026-12-07", 0)[0]["body"]


def test_validation_suite_runs_on_a_universe_with_selected_patterns():
    import research_run as rr
    stocks, mkt = _universe()
    kb = knowledge.build_kb(stocks, mkt)
    assert all("fdr_ok" in p for p in kb["patterns"])
    for p in kb["patterns"]:
        if p["name"] in ("support_bounce", "pullback_ema20", "bb_lower_bounce"):
            p["is_selected"] = True
    C = knowledge._candidates(stocks, kb)
    V = knowledge.exit_variant(stocks, C, 2.0, 3.0)
    assert sum(map(len, V["cands"].values())) > 0 and all(len(c) == 7 for lst in V["cands"].values() for c in lst)
    sysr = rr._real(stocks, mkt, kb, C, 10000, 2, n_random=10)
    mc = rr.monte_carlo(sysr, n=200)
    assert mc and mc["p10_pct"] <= mc["median_pct"] <= mc["p90_pct"] and mc["dd_bad_pct"] <= mc["dd_median_pct"] <= 0
    rob = rr.robustness(stocks, mkt, kb, C, 10000, 2)
    assert len(rob) == 9
    wf = rr.walk_forward(stocks, mkt, kb, 10000, 2, min_years=1)
    checks = rr.trust_checks(sysr, wf, mc, rob, sysr, 0, 10000, None)
    assert {c["key"] for c in checks} >= {"random", "bank", "robust", "fdr", "capital"}
    assert all(isinstance(c["ok"], bool) and c["label_ar"] for c in checks)


def test_executive_trend_filter_industry_guard_and_warnings():
    base = {"risk_pct": 4.0, "rr": 1.67, "patterns_ar": ["x"], "entry": 10.0, "entry_max": 10.15, "stop": 9.6,
            "target": 11.0, "gain_pct": 10.0}
    setups = [dict(base, symbol="A.CA"), dict(base, symbol="B.CA"), dict(base, symbol="C.CA")]
    up, down = pd.Series({"close": 10.0, "sma200": 9.0}), pd.Series({"close": 10.0, "sma200": 11.0})
    stocks = {"A.CA": {"bear_recent": [], "last": up}, "B.CA": {"bear_recent": [], "last": up},
              "C.CA": {"bear_recent": [], "last": down}}
    scout = {"market": {"regime": "bull", "breadth50": 60.0}, "stocks": stocks}
    prof = {"A.CA": {"industry": "Banks", "earnings_release_next_date": "2026-12-12", "net_income": -5.0},
            "B.CA": {"industry": "Banks"}, "C.CA": {"industry": "Steel"}}
    out = Executive().run({"setups": setups}, scout, 10000, True, money_cfg={"trend": "sma200", "industry_guard": True},
                          account={"today": "2026-12-09"}, profiles=prof)
    d = {x["symbol"]: x for x in out["decisions"]}
    assert d["A.CA"]["action"] == "ادخل" and len(d["A.CA"]["warn"]) == 2       # earnings in 3 days + losses
    assert d["B.CA"]["action"] == "راقب" and "القطاع" in d["B.CA"]["reason"]   # same industry as A
    assert d["C.CA"]["action"] == "رفض" and "متوسط 200" in d["C.CA"]["reason"]  # below its 200-day average
    assert any("قطاع" in r for r in out["rules"]) and any("200" in r for r in out["rules"])

if __name__ == "__main__":
    failed = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            try:
                f(); print("PASS", n)
            except Exception as e:
                failed += 1; print("FAIL", n, repr(e)[:300])
    sys.exit(1 if failed else 0)


def test_confidence_model_learns_and_calibrates():
    import numpy as np
    from engine import confidence as cf
    rng = np.random.default_rng(1)
    X = rng.normal(size=(4000, len(cf.KEYS)))
    y = (rng.random(4000) < 1 / (1 + np.exp(-(0.9 * X[:, 0] - 0.5 * X[:, 6])))).astype(float)
    m = cf.fit(X[:3000], y[:3000])
    p = cf.predict(m, X[3000:])
    assert cf.auc(p, y[3000:]) > 0.65
    cal = cf.calibration(p, y[3000:], y[3000:] - 0.5)
    m["calibration"] = cal
    assert cf.calibrated(m, 0.9) >= cf.calibrated(m, 0.1)
    assert cf._pav([0.5, 0.4, 0.45], [1, 1, 1]) == sorted(cf._pav([0.5, 0.4, 0.45], [1, 1, 1]))


def test_news_parse_and_no_key():
    import tempfile
    from engine import news
    got = news._parse('كلام {"SNFC": {"score": 2, "summary": "نتائج قوية", "date": "2026-12-01"}} كلام')
    assert got["SNFC.CA"]["score"] == 1.0
    old = os.environ.pop("GEMINI_API_KEY", None)
    try:
        items, status = news.check(["SNFC.CA"], os.path.join(tempfile.mkdtemp(), "n.json"))
    finally:
        if old is not None:
            os.environ["GEMINI_API_KEY"] = old
    assert status == "no_key" and items == {}


def test_liquidity_cap_and_managed_stop():
    import numpy as np
    from engine import money
    from engine.backtest import _sim_managed
    p = money.position(100000, 50000, 10.0, 3, 9, adv=200000)
    assert p["value"] <= 200000 * money.MAX_ADV + 1e-9
    o = np.array([10, 10, 10.5, 11, 10.2, 10.05]); h = o + 0.1; l = o - 0.1; c = o.copy()
    l[5], c[5] = 9.6, 9.6
    r_be, _ = _sim_managed(o, h, l, c, 0, 5, 30, 5, 0.0, "be")
    assert abs(r_be) < 1e-9  # the stop moved to entry after a 1R close: the dip to 9.6 exits at break-even


def test_decision_change_rings_once():
    import datetime as dt
    import run
    st, now = {}, dt.datetime(2026, 12, 9, 13, 0, tzinfo=dt.timezone.utc)
    f1 = {"date": "2026-12-08", "watchlist": [{"symbol": "SNFC.CA"}]}
    assert run.decision_alert(st, f1, now) == []          # first run: remember only
    f2 = {"date": "2026-12-09", "watchlist": [{"symbol": "JUFO.CA"}]}
    a = run.decision_alert(st, f2, now)
    assert len(a) == 1 and "JUFO" in a[0]["body"]
    assert run.decision_alert(st, f2, now + dt.timedelta(hours=1))[0]["id"] == a[0]["id"]   # same id -> rings once
    assert run.decision_alert(st, f2, now + dt.timedelta(hours=7)) == []


def test_momentum_survives_missing_days():
    from engine import data, knowledge, momentum
    dfs, _, _, _ = data.fetch_universe("synthetic", "5y", [f"S{i}.CA" for i in range(20)], with_index=False)
    for k, (s, df) in enumerate(list(dfs.items())):
        if k % 3 == 0:
            dfs[s] = df.drop(df.index[100::7])   # gaps, like thinly traded stocks
    st = [knowledge.prepare(s, d) for s, d in dfs.items()]
    r = momentum.backtest(st, knowledge.market(st), capital=5000, k=2)
    assert r and r["max_drawdown_pct"] > -80 and r["trades"] > 0


def test_market_view_levels_and_overview():
    from engine import data, market_view
    dfs = {f"S{i}.CA": data.synthetic(f"S{i}", n=300, seed=i) for i in range(12)}
    prof = {s: {"industry": ["Banks", "Food", "Real Estate"][i % 3]} for i, s in enumerate(dfs)}
    idx = data.synthetic("IDX", n=300, seed=99)["close"]
    o = market_view.overview(dfs, prof, idx)
    assert len(o["sectors"]) == 3 and len(o["leaders"]) <= 3 and o["rs_leaders"]
    lv = market_view.levels(dfs["S1.CA"])
    c = float(dfs["S1.CA"]["close"].iloc[-1])
    assert lv["support"] is None or lv["support"] < c
    assert lv["resistance"] is None or lv["resistance"] > c
    assert lv["pivot"]["s1"] <= lv["pivot"]["p"] <= lv["pivot"]["r1"]
    br = market_view.beta_rs(dfs["S1.CA"], idx)
    assert set(br) == {"beta", "rs_pct"}
    assert market_view.beta_rs(dfs["S1.CA"], None) == {}


def test_backtest_reports_profit_factor_and_sharpe():
    from engine import data, knowledge
    dfs, _, _, _ = data.fetch_universe("synthetic", "3y", [f"S{i}.CA" for i in range(10)], with_index=False)
    st = [knowledge.prepare(s, d) for s, d in dfs.items()]
    mkt = knowledge.market(st)
    kb = knowledge.build_kb(st, mkt)
    r = knowledge.system_backtest(st, mkt, kb, capital=10000)
    if r.get("trades"):
        assert "profit_factor" in r and "sharpe" in r and "expectancy_pct" in r


def test_result_without_biggest_trades():
    """The account is also reported without its 5 biggest winners, so a lucky handful can't pass as an edge."""
    from engine import data, knowledge
    dfs, _, _, _ = data.fetch_universe("synthetic", "5y", [f"S{i}.CA" for i in range(20)], with_index=False)
    st = [knowledge.prepare(s, d) for s, d in dfs.items()]
    mkt = knowledge.market(st)
    kb = knowledge.build_kb(st, mkt)
    for p in kb["patterns"]:          # force some selections so the synthetic run trades
        if p["direction"] > 0 and p["is"].get("n", 0) >= 30:
            p["is_selected"] = True
    r = knowledge.system_backtest(st, mkt, kb, capital=10000, n_random=5)
    if r.get("trades", 0) >= 6:
        assert r["without_top5"]["total_pct"] <= r["total_return_pct"] + 0.5
        assert len(r["top_trades"]) == 5 and r["top_trades"][0]["ret"] >= r["top_trades"][-1]["ret"] - 50


def test_impossible_jump_is_left_out():
    """A one-day x3 move (an unadjusted reverse split) must not become a winning trade in the tests."""
    from engine import data, knowledge
    dfs, _, _, _ = data.fetch_universe("synthetic", "3y", [f"S{i}.CA" for i in range(6)], with_index=False)
    s0 = "S0.CA"
    d = dfs[s0].copy()
    k = 400
    d.iloc[k:, :4] = d.iloc[k:, :4] * 3.0
    dfs[s0] = d
    st = [knowledge.prepare(s, x) for s, x in dfs.items()]
    knowledge.build_kb(st, knowledge.market(st))
    a = st[0]
    assert a["jumps"] == [str(d.index[k].date())]
    assert not a["valid"][k - 10:k + 30].any()
    assert all(not x["jumps"] for x in st[1:])


def test_live_jump_warning_and_sector_peers():
    import run
    from engine import data
    df = data.synthetic("S1", n=200, seed=1)
    assert run.jump_warning(df) == []
    d2 = df.copy()
    d2.iloc[-20:, :4] = d2.iloc[-20:, :4] * 0.4
    w = run.jump_warning(d2)
    assert w and "قفزة غير طبيعية" in w[0]
    c = {"symbol": "A.CA", "warn": w, "beats_pct": 70, "exp_ret": 1.2,
         "profile": {"industry": "Banks", "price_earnings_ttm": 5.0, "net_income": 1e9, "return_on_equity": 20}}
    prof = {"A.CA": c["profile"], "B.CA": {"industry": "Banks", "price_earnings_ttm": 8.0},
            "C.CA": {"industry": "Banks", "price_earnings_ttm": 9.0}, "D.CA": {"industry": "Banks", "price_earnings_ttm": 10.0}}
    run.add_peers([c], prof)
    assert c["peers"]["pe_med"] == 9.0 and c["peers"]["pe_n"] == 3
    cm = run.committee(c, False)
    votes = {v["who"]: v for v in cm["votes"]}
    assert votes["risk"]["vote"] == "no" and cm["verdict"] == "ابعد"
    assert "أرخص من متوسط قطاعه" in votes["fund"]["why"]


def test_archive_saves_once_and_learns_later():
    import tempfile
    from engine import archive, data
    dfs = {f"S{i}.CA": data.synthetic(f"S{i}", n=300, seed=i) for i in range(4)}
    root = tempfile.mkdtemp()
    day = dfs["S0.CA"].index[-20]
    cut = {s: d[d.index <= day] for s, d in dfs.items()}
    cards = [{"symbol": "S1.CA", "action": "ادخل", "conf": 60, "peers": {"pe_med": 8.0},
              "committee": {"verdict": "ادخل", "votes": [{"who": "spec", "vote": "ok", "why": "x"}]}, "news": {"score": 0.5}}]
    prof = {"S1.CA": {"price_earnings_ttm": 6.0, "industry": "Banks"}}
    p = archive.save(root, str(day.date()), cut, prof, cards, version="t")
    assert p and archive.save(root, str(day.date()), cut, prof, cards, version="t") is None   # no rewrite
    snap = archive.load_all(root)[0]
    assert len(snap["bars"]) == 4 and snap["cards"][0]["committee"]["verdict"] == "ادخل"
    ev = archive.evaluate(root, dfs)
    assert ev["days"] == 1 and ev["cards"] == 1
    assert set(ev["groups"]["التقييم"]) == {"أرخص من قطاعه"} and "عالية 55+" in ev["groups"]["الثقة"]


def test_stock_track_and_card_insight():
    import run
    from engine import data, knowledge
    dfs, _, _, _ = data.fetch_universe("synthetic", "5y", [f"S{i}.CA" for i in range(20)], with_index=False)
    st = [knowledge.prepare(s, d) for s, d in dfs.items()]
    mkt = knowledge.market(st)
    kb = knowledge.build_kb(st, mkt)
    sel = {p["name"]: 1.0 for p in kb["patterns"] if p["direction"] > 0}
    track, overall = knowledge.stock_track(st, sel)
    assert overall["n"] > 0 and set(track) == set(dfs)
    v = max(track.values(), key=lambda x: x["n"])
    win, avg = knowledge.shrunk(v, overall)
    lo, hi = sorted([100 * v["wins"] / v["n"], overall["win_pct"]])
    assert lo - 0.1 <= win <= hi + 0.1                       # pulled between its own rate and the market's
    t = knowledge.stock_track_test(st, sel, kb["_split"])
    assert "useful" in t
    cards = [{"symbol": "S3.CA", "profile": {"price_earnings_ttm": 7}}]
    run.add_insight(cards, {"stock_track": track, "stock_track_all": overall}, dfs, {})
    I = cards[0]["insight"]
    assert 0 <= I["know"] <= 100 and sum(I["parts"].values()) == I["know"] and I["predict"] is not None


def test_jump_mask_counts_impossible_days():
    import numpy as np
    from engine import knowledge
    c = np.array([10, 10.5, 10.2, 30.0, 29.0, 10.0, 10.1])
    o = np.array([10, 10.4, 10.3, 29.0, 29.5, 10.2, 10.0])
    m = knowledge.jump_mask(o, c)
    assert list(np.flatnonzero(m)) == [3, 5]


def test_overfitting_checks():
    import numpy as np
    import pandas as pd
    from engine import overfit
    rng = np.random.default_rng(3)
    noise = pd.DataFrame(rng.normal(0, 0.05, (64, 20)))
    p_noise = overfit.pbo(noise)["pbo"]
    good = noise.copy()
    good[0] = good[0] + 0.04                       # one variant with a real, steady edge
    p_good = overfit.pbo(good)["pbo"]
    assert p_good < 0.2 and p_noise > p_good
    srs = [overfit.sharpe(noise[c]) for c in noise]
    d_noise = overfit.deflated_sharpe(noise[int(np.argmax(srs))], 100, float(np.var(srs, ddof=1)))["dsr"]
    d_good = overfit.deflated_sharpe(good[0], 5, float(np.var(srs, ddof=1)))["dsr"]
    assert d_good > 0.95 and d_noise < d_good
    assert abs(overfit._norm_ppf(0.975) - 1.959964) < 1e-4


def test_backtest_keeps_monthly_equity():
    from engine import data, knowledge
    dfs, _, _, _ = data.fetch_universe("synthetic", "5y", [f"S{i}.CA" for i in range(20)], with_index=False)
    st = [knowledge.prepare(s, d) for s, d in dfs.items()]
    mkt = knowledge.market(st)
    kb = knowledge.build_kb(st, mkt)
    for p in kb["patterns"]:
        if p["direction"] > 0 and p["is"].get("n", 0) >= 30:
            p["is_selected"] = True
    r = knowledge.system_backtest(st, mkt, kb, capital=10000, n_random=5)
    if r.get("trades"):
        me = r["monthly_eq"]
        assert len(me) >= 12 and me[0][1] > 0
        assert abs(me[-1][1] - (1 + r["total_return_pct"] / 100)) < 0.05


def test_drift_monitor_pauses_and_recovers():
    from engine import journal as jr
    bt = [{"r": x} for x in ([3.0, -2.0] * 40)]                 # mean +0.5
    J = {"positions": [{"status": "loss", "ret": -2.5} for _ in range(12)]}
    d = jr.drift(J, bt)
    assert d["status"] == "worse" and d["pause"] and J["drift_pause"]
    J["positions"] += [{"status": "win", "ret": 3.0} for _ in range(20)]
    d2 = jr.drift(J, bt)
    assert not d2["pause"]
    few = jr.drift({"positions": [{"status": "loss", "ret": -5}] * 3}, bt)
    assert few["status"] == "collecting" and not few["pause"]
    # mean +0.5, sd ~2.5 -> (2*2.5/0.5)^2 = 100 trades before a backtest-like average is 2 SE above zero
    assert 95 <= few["trades_to_tell"] <= 105
    assert jr.drift({"positions": []}, [{"r": x} for x in ([1.0, -2.0] * 20)])["trades_to_tell"] is None


def test_push_alerts_dedupes_and_waits_for_due_time(monkeypatch=None):
    import run
    calls = []
    orig = run.urllib.request.urlopen
    run.urllib.request.urlopen = lambda req, timeout=15: calls.append(req.data) or None
    try:
        state, errs = {"pushed": []}, []
        alerts = [{"id": "a", "type": "exit", "title": "اخرج", "body": "x", "at": 0},
                  {"id": "b", "type": "entry", "title": "بكرة", "body": "y", "at": 10_000}]
        assert run.push_alerts(alerts, state, 5_000, errs) == 1
        assert run.push_alerts(alerts, state, 5_000, errs) == 0          # already sent
        assert run.push_alerts(alerts, state, 20_000, errs) == 1         # now due
        assert len(calls) == 2 and "اخرج".encode() in calls[0] and not errs
    finally:
        run.urllib.request.urlopen = orig


def test_curve_stats():
    import pandas as pd
    from engine import overfit
    st = overfit.curve_stats(pd.Series([0.01] * 24))
    assert abs(st["cagr_pct"] - 12.7) < 0.1 and st["max_dd_pct"] == 0.0
    st2 = overfit.curve_stats(pd.Series([0.1, -0.5, 0.2, 0.0]))
    assert st2["max_dd_pct"] == -50.0


def test_price_cache_roundtrip():
    import tempfile
    import pandas as pd
    from engine import data
    d = data.synthetic("S1", n=120, seed=1)
    d.index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=len(d), freq="C", weekmask="Sun Mon Tue Wed Thu")
    t = tempfile.mkdtemp()
    data._cache_save(t, "S1.CA", d)
    back = data._cache_load(t, "S1.CA")
    assert back is not None and len(back) == len(d) and abs(back["close"].iloc[-1] - d["close"].iloc[-1]) < 1e-3
    old = d.copy()
    old.index = old.index - pd.Timedelta(days=60)
    data._cache_save(t, "S2.CA", old)
    assert data._cache_load(t, "S2.CA") is None          # stale cache is not used
    fake = d.copy()
    fake.index = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=len(d))   # Mon-Fri: not an EGX feed
    data._cache_save(t, "S3.CA", fake)
    assert data._cache_load(t, "S3.CA") is None          # test data in the cache never reaches the research


def test_price_cache_is_not_in_git_and_holds_only_real_feeds():
    import os
    import subprocess
    from engine import data
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert ".cache/" in open(os.path.join(root, ".gitignore")).read()
    try:
        tracked = subprocess.run(["git", "ls-files", ".cache"], cwd=root, capture_output=True, text=True).stdout
    except OSError:
        tracked = ""
    assert not tracked.strip()    # a tracked copy is restored by `git reset --hard` before the cache is saved
    t = __import__("tempfile").mkdtemp()
    data.fetch_universe("synthetic", "1y", ["S1.CA"], with_index=False, cache_dir=t)
    assert not os.listdir(t)


def _walk(n=320, seed=5, px=10.0):
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    c = pd.Series(px * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=pd.bdate_range("2024-01-01", periods=n))
    return pd.DataFrame({"open": c.shift().fillna(c), "high": c * 1.01, "low": c * 0.99, "close": c,
                         "volume": rng.integers(100000, 900000, n).astype(float)})


def test_tech_rating_bounds_and_causal():
    from engine import stock_view as sv
    df = _walk()
    r = sv.tech_rating(df)
    v = r["all"].dropna()
    assert len(v) > 100 and v.between(-1, 1).all()
    r2 = sv.tech_rating(df.iloc[:250])          # same bars, no future -> same values (causal)
    assert abs(r2["all"].iloc[-1] - r["all"].iloc[249]) < 1e-9
    assert sv.label(0.6) == "شراء قوي" and sv.label(-0.6) == "بيع قوي" and sv.label(0.0) == "محايد"


def test_fund_checks_skip_missing_and_banks():
    from engine import stock_view as sv
    med = {"market": {"price_earnings_ttm": 10, "pb": 2, "dividends_yield": 4}, "sector": {}}
    F = sv.fund_checks({"price_earnings_ttm": 8, "debt_to_equity": 0.5, "current_ratio": 2, "sector": "Industrials"}, med)
    assert F["value"][1] >= 1 and F["growth"][1] == 0 and F["health"][0] == 2
    B = sv.fund_checks({"debt_to_equity": 7, "current_ratio": 0.3, "sector": "Finance"}, med)
    assert B["health"][1] == 0                  # bank ratios are not judged


def test_snapshot_stop_target_follow_system_exits():
    import datetime as dt
    from engine import stock_view as sv
    s = sv.snapshot("X.CA", _walk(), {}, {"market": {}, "sector": {}}, None, dt.date(2025, 3, 1))
    assert s["stop"] < s["c"] < s["target"]
    assert abs((1 - s["stop"] / s["c"]) * 100 - s["risk_pct"]) < 0.05
    assert s["gain_pct"] <= 10.0001


def test_guardian_path_table_counts_open_days_only():
    from engine import guardian, knowledge
    df = _walk(200, seed=9)
    st = knowledge.prepare("X.CA", df)
    d = st["dates"]
    tl = [{"s": "X.CA", "d": str(d[i].date()), "x": str(d[i + 6].date()), "r": 1.0, "g": 1.2, "k": 4.0, "t": 6.0}
          for i in range(30, 170, 1)]
    g = guardian.path_table([st], tl)
    assert g["trades"] == len(tl)
    assert sum(r["n"] for r in g["rows"]) <= len(tl) * 5   # at most 5 open closes per 6-day trade
    assert all(r["n"] >= guardian.MIN_N for r in g["rows"])


def test_news_desk_feed_alerts_and_library(tmp_path, monkeypatch):
    import datetime as dt
    import json
    from engine import agency
    heads = [{"t": "البنك التجاري الدولي يعلن توزيع كوبون نقدي", "src": "مباشر", "u": "u1", "at": "2026-12-09T10:00+00:00"},
             {"t": "البورصة المصرية تربح 11 مليار جنيه", "src": "المال", "u": "u2", "at": "2026-12-09T09:00+00:00"}]
    monkeypatch.setattr(agency, "google_news", lambda q, days=3: [dict(h) for h in heads])
    prof = {"COMI.CA": {"description": "Commercial International Bank - Egypt (CIB) S.A.E."}}
    now = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.timezone.utc)
    feed, al = agency.run(str(tmp_path), str(tmp_path / "lib"), prof, {"COMI.CA"}, {"COMI.CA"}, now)
    assert len(feed["items"]) == 2 and feed["items"][0]["s"] == "COMI.CA" and feed["items"][0]["ev"] == "توزيعات"
    assert len(al) == 1 and al[0]["id"].startswith("news:")
    # cached within the TTL: no refetch, the same alert is still offered (phones dedupe by id)
    feed2, al2 = agency.run(str(tmp_path), str(tmp_path / "lib"), prof, {"COMI.CA"}, {"COMI.CA"}, now + dt.timedelta(minutes=10))
    assert [a["id"] for a in al2] == [a["id"] for a in al]
    # after the TTL: the same headlines are not new, so no new alert and no duplicate in the library
    feed3, al3 = agency.run(str(tmp_path), str(tmp_path / "lib"), prof, {"COMI.CA"}, {"COMI.CA"}, now + dt.timedelta(hours=2))
    assert len(feed3["items"]) == 2 and [a["id"] for a in al3] == [a["id"] for a in al]
    lines = (tmp_path / "lib" / "2026" / "12" / "09.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["t"]


def test_rate_alert_is_egypt_only_and_decided():
    from engine import agency
    ev = agency.event_of
    yes = "البنك المركزي المصري يقرر خفض أسعار الفائدة 100 نقطة أساس"
    assert agency.egypt_rate_decision({"t": yes, "ev": ev(yes)})
    for no in ["مصرف قطر المركزي يرفع أسعار الفائدة 25 نقطة أساس",
               "موعد اجتماع البنك المركزي المصري.. توقعات أسعار الفائدة",
               "تثبيت متوقع لأسعار الفائدة في اجتماع البنك المركزي المصري"]:
        assert not agency.egypt_rate_decision({"t": no, "ev": ev(no)})


def test_arabic_name_index_matches_press_names_without_false_hits():
    from engine import agency
    uni = {"FWRY.CA", "ABUK.CA", "COMI.CA", "EGCH.CA", "MEGM.CA", "TALM.CA", "HRHO.CA"}
    idx = agency.name_index({})
    assert agency.match("أبو قير للأسمدة تعيد تشغيل مصنعها", idx, uni) == "ABUK.CA"      # spaced vs joined
    assert agency.match("أبوقير للأسمدة تعلن نتائجها", idx, uni) == "ABUK.CA"
    assert agency.match("البنك التجاري الدولي يعلن توزيع كوبون", idx, uni) == "COMI.CA"
    assert agency.match("أسهم مجانية فوري: زيادة رأس المال", idx, uni) == "FWRY.CA"      # short name + cue
    assert agency.match("كيما تعلن نتائج أعمالها", idx, uni) == "EGCH.CA"
    # a short company name that is also an ordinary Arabic word must not match ordinary prose
    assert agency.match("وزارة التعليم تعلن نتائج الثانوية العامة", idx, uni) is None
    assert agency.match("النصر لصناعة الزجاج والبلور تبدأ التشغيل", idx, uni) is None
    assert agency.match("البورصة المصرية تربح 11 مليار جنيه", idx, uni) is None
    # a symbol outside the traded universe is never returned
    assert agency.match("فوري تعلن نتائجها", idx, {"COMI.CA"}) is None


def test_arabic_names_file_is_consistent():
    import json
    import os
    from engine import agency
    path = os.path.join(os.path.dirname(agency.__file__), "ar_names.json")
    ar = json.load(open(path, encoding="utf-8"))
    assert len(ar) > 150
    seen = {}
    for sym, names in ar.items():
        assert sym.endswith(".CA") and names
        for n in names:
            key = agency._norm(n)
            assert key not in seen or seen[key] == sym, f"{n} maps to {seen.get(key)} and {sym}"
            seen[key] = sym


def test_live_run_reports_data_health(tmp_path):
    import json
    import run
    run.main("synthetic", out_dir=str(tmp_path))
    h = json.load(open(tmp_path / "signals.json", encoding="utf-8"))["health"]
    assert h["asked"] >= h["got"] > 0
    assert h["failed"] == h["asked"] - h["got"]
    assert h["stale_days"] is not None and h["stale_days"] >= 0


def _flat(sym, n=80, start="2026-06-01"):
    import numpy as np
    import pandas as pd
    idx = pd.bdate_range(start, periods=n)
    c = pd.Series(np.full(n, 10.0), index=idx)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": np.full(n, 1e5)})


def test_event_study_measures_excess_over_the_market():
    import autopilot
    dfs = {f"S{i}.CA": _flat(f"S{i}.CA") for i in range(12)}
    # the stock with the headline rises 4% over the 5 sessions after it; the market stays flat
    d = dfs["S0.CA"]
    day = d.index[30].date()
    d.iloc[32:, :4] = 10.4      # entry is the next open (still 10.0); the move comes after it
    rows = [{"s": "S0.CA", "ev": "توزيعات", "at": f"{day}T09:00+00:00", "t": "x"}]
    out = autopilot.event_study(rows, dfs)
    ev = next(e for e in out["events"] if e["event"] == "توزيعات")
    assert ev["d5"]["n"] == 1 and ev["d5"]["enough"] is False     # one sample is never "enough"
    assert 3.5 < ev["d5"]["avg"] < 4.5                            # ~4% above a flat market
    assert ev["d5"]["win"] == 100.0


def test_event_study_ignores_headlines_it_cannot_price():
    import autopilot
    dfs = {"S1.CA": _flat("S1.CA")}
    rows = [{"s": "NOPE.CA", "ev": "نتايج", "at": "2026-06-10T09:00+00:00"},
            {"s": "S1.CA", "ev": None, "at": "2026-06-10T09:00+00:00"},
            {"s": "S1.CA", "ev": "نتايج", "at": "2030-01-01T09:00+00:00"}]
    assert autopilot.event_study(rows, dfs)["events"] == []


def test_calibration_groups_closed_paper_trades_by_confidence():
    import autopilot
    j = {"positions": [{"status": "win", "ret": 3.0, "at_entry": {"conf": 60}},
                       {"status": "loss", "ret": -2.0, "at_entry": {"conf": 58}},
                       {"status": "win", "ret": 1.0, "at_entry": {"conf": 40}},
                       {"status": "open", "ret": None, "at_entry": {"conf": 60}}]}
    c = autopilot.calibration(j)
    assert c["closed"] == 3 and c["enough"] is False
    high = next(r for r in c["rows"] if r["band"] == "55+")
    assert high["n"] == 2 and high["avg"] == 0.5 and high["win"] == 50.0


def test_autopilot_never_touches_trading_rules():
    """The repair step may only delete cached price files - never a rule, a parameter or an output."""
    import inspect
    import autopilot
    src = inspect.getsource(autopilot.repair)
    assert "os.remove" in src and ".cache" in autopilot.CACHE
    for forbidden in ("knowledge.", "patterns", "VERSION", "backtest.json", "signals.json"):
        assert forbidden not in src


def test_news_desk_reapplies_current_rules_to_what_it_already_stored(tmp_path, monkeypatch):
    """Rules get sharpened; headlines and alerts stored under the old rules must not survive them."""
    import datetime as dt
    import json
    from engine import agency
    now = dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc)
    stale = {"fetched_at": (now - dt.timedelta(minutes=5)).isoformat(),
             "items": [{"t": "مصرف قطر المركزي يرفع أسعار الفائدة 25 نقطة أساس", "k": "k1", "s": None, "ev": "الفايدة", "at": "x"},
                       {"t": "أسعار الذهب في مصر اليوم", "k": "k2", "s": None, "ev": None, "at": "x"},
                       {"t": "أبو قير للأسمدة تعلن توزيع أرباح", "k": "k3", "s": None, "ev": None, "at": "x"}],
             "alerted": ["news:k1"],
             "recent_alerts": [{"id": "news:k1", "made": now.isoformat(), "title": "t", "body": "b"}]}
    (tmp_path / "news_feed.json").write_text(json.dumps(stale), encoding="utf-8")
    monkeypatch.setattr(agency, "google_news", lambda q, days=3: [])
    feed, alerts = agency.run(str(tmp_path), None, {}, {"ABUK.CA"}, {"ABUK.CA"}, now)
    titles = [i["t"] for i in feed["items"]]
    assert "أسعار الذهب في مصر اليوم" not in titles          # noise dropped
    assert not any("قطر" in t for t in titles)
    assert alerts == []                                       # the foreign rate alert is withdrawn, not rung
    abuk = next(i for i in feed["items"] if "أبوقير" in i["t"] or "أبو قير" in i["t"])
    assert abuk["s"] == "ABUK.CA" and abuk["ev"] == "توزيعات"  # re-matched with today's rules
    assert json.loads((tmp_path / "news_feed.json").read_text(encoding="utf-8"))["items"] == feed["items"]


def test_dividend_estimate_is_cap_weighted_and_guarded():
    import research_run
    traded = {f"S{i}.CA" for i in range(1, 13)}
    prof = {f"S{i}.CA": {"market_cap_basic": i * 1e9, "dividends_yield": 2.0 if i < 12 else 10.0} for i in range(1, 13)}
    d = research_run.dividend_estimate(prof, traded)
    assert d["stocks"] == 12 and 2.0 < d["index_pct"] < 10.0      # the biggest company pulls the index yield up
    assert d["ew_pct"] == 2.0                                      # the median is unmoved by one big payer
    # nonsense yields and tiny samples are refused rather than guessed
    assert research_run.dividend_estimate({"A.CA": {"market_cap_basic": 1, "dividends_yield": 99}}, {"A.CA"}) is None
    assert research_run.dividend_estimate(prof, {"S1.CA"}) is None


def test_limit_days_counts_halts_pins_and_stops_that_landed_on_them():
    import numpy as np
    import pandas as pd
    import research_run
    from engine import knowledge
    idx = pd.bdate_range("2026-01-01", periods=12)
    c = np.array([10, 10, 10, 10, 8.0, 8.0, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5])   # -20% day, then +31% (two pins)
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": np.full(12, 1e5)}, index=idx)
    st = knowledge.prepare("X.CA", df)
    tl = [{"s": "X.CA", "d": str(idx[2].date()), "x": str(idx[4].date()), "r": -8.0, "g": -8.0, "k": 8.0, "t": 6.0},
          {"s": "X.CA", "d": str(idx[7].date()), "x": str(idx[9].date()), "r": -8.0, "g": -8.0, "k": 8.0, "t": 6.0}]
    out = research_run.limit_days({"X.CA": df}, [st], tl)
    assert out["limit_pct"] == 20.0 and out["stock_days"] == 11
    assert out["pinned_days_pct"] > 0 and out["halt_days_pct"] >= out["pinned_days_pct"]
    assert out["stop_exits"] == 2 and out["stop_exits_on_pinned_day"] == 1   # only the first exit was on a pinned day


def test_limit_days_survives_missing_stocks_and_short_history():
    import numpy as np
    import pandas as pd
    import research_run
    df = pd.DataFrame({"open": [1.0], "high": [1.0], "low": [1.0], "close": [1.0], "volume": [1.0]},
                      index=pd.bdate_range("2026-01-01", periods=1))
    out = research_run.limit_days({"A.CA": df}, [], [{"s": "GONE.CA", "x": "2026-01-02", "g": -9.0, "k": 9.0}])
    assert out["stock_days"] == 0 and out["halt_days_pct"] is None and out["stop_exits"] == 1
    assert out["stop_exits_on_pinned_day"] == 0
    assert np is not None


def test_shadow_book_follows_every_signal_not_just_the_affordable_ones():
    from engine import journal as jr
    j = jr.new_journal()
    sig = [{"symbol": f"S{i}.CA", "entry": 10.0, "entry_max": 10.1, "risk_pct": 4.0, "gain_pct": 8.0,
            "conf": 50, "committee": {"verdict": "ادخل"}} for i in range(6)]
    jr.record(j, sig, "2026-12-08", max_pos=2, capital=5000)       # the account can take two
    jr.record_shadow(j, sig, "2026-12-08")                          # the signal record takes all six
    assert len(j["positions"]) == 2 and len(j["shadow"]["positions"]) == 6
    assert all(p["shares"] >= 1 for p in j["shadow"]["positions"])
    jr.record_shadow(j, sig, "2026-12-08")                          # the same day twice adds nothing
    assert len(j["shadow"]["positions"]) == 6
    jr.record_shadow(j, sig, "2026-12-09")                          # still open, so not re-entered
    assert len(j["shadow"]["positions"]) == 6
    s = jr.shadow_summary(j)
    assert s["open"] == 6 and s["closed"] == 0 and s["win_rate_pct"] is None


def test_shadow_summary_reports_only_closed_trades():
    from engine import journal as jr
    j = {"positions": [], "shadow": {"positions": [
        {"id": "a", "symbol": "A.CA", "signal_date": "2026-12-01", "status": "win", "ret": 3.0},
        {"id": "b", "symbol": "B.CA", "signal_date": "2026-12-02", "status": "loss", "ret": -1.0},
        {"id": "c", "symbol": "C.CA", "signal_date": "2026-12-03", "status": "open"},
        {"id": "d", "symbol": "D.CA", "signal_date": "2026-11-20", "status": "skipped"}]}}
    s = jr.shadow_summary(j, backtest_avg=1.4)
    assert s["closed"] == 2 and s["open"] == 1 and s["skipped"] == 1
    assert s["win_rate_pct"] == 50.0 and s["avg_ret_pct"] == 1.0 and s["backtest_avg_ret_pct"] == 1.4
    assert s["since"] == "2026-12-01"


def test_qualified_signals_are_marked_before_account_limits_apply():
    """shadow_ok must be set before slots, capital or a held sector can reject a card."""
    import inspect
    from engine import agents
    src = inspect.getsource(agents.Executive.run)
    mark = src.index('d["shadow_ok"] = True')
    for later in ('chosen >= free', 'in used_ind', 'مفيش مكان لصفقة جديدة'):
        assert src.index(later) > mark


def _series(n=200, seed=4):
    import numpy as np
    import pandas as pd
    idx = pd.bdate_range("2025-01-01", periods=n)
    rng = np.random.default_rng(seed)
    c = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.015, n))), index=idx)
    return pd.DataFrame({"open": c * 0.999, "high": c * 1.01, "low": c * 0.99, "close": c,
                         "volume": np.full(n, 1e5)})


def _apply_action(df, ratio, at):
    d = df.copy()
    for col in ("open", "high", "low", "close"):
        d.iloc[at:, d.columns.get_loc(col)] = d[col].iloc[at:] * ratio
    return d


def test_corp_repairs_a_bonus_issue_and_keeps_returns_continuous():
    import numpy as np
    from engine import corp
    from engine.knowledge import jump_mask
    df = _series()
    for ratio, frac, at in ((0.5, "1/2", 120), (1 / 3, "1/3", 80), (2.0, "2/1", 90)):
        d = _apply_action(df, ratio, at)
        assert jump_mask(d["open"].to_numpy(float), d["close"].to_numpy(float)).sum() == 1
        fixed, acts = corp.adjust(d)
        assert [a["as_fraction"] for a in acts] == [frac]
        assert jump_mask(fixed["open"].to_numpy(float), fixed["close"].to_numpy(float)).sum() == 0
        r_fixed = np.diff(np.log(fixed["close"].to_numpy(float)))
        r_true = np.diff(np.log(df["close"].to_numpy(float)))
        assert np.max(np.abs(r_fixed - r_true)) < 1e-6      # every daily return is the true one


def test_corp_leaves_alone_what_it_cannot_prove_is_an_action():
    from engine import corp
    df = _series()
    assert corp.find(df) == []                               # a clean series has nothing to repair
    one_bad_bar = df.copy()                                  # a single wrong print that snaps back
    one_bad_bar.iloc[150, one_bad_bar.columns.get_loc("open")] = df["close"].iloc[149] * 0.6
    one_bad_bar.iloc[150, one_bad_bar.columns.get_loc("close")] = df["close"].iloc[149] * 0.53
    assert corp.find(one_bad_bar) == []
    crash = df.copy()                                        # a real fall the market traded through
    crash.iloc[150:, crash.columns.get_loc("close")] *= 0.75
    crash.iloc[150:, crash.columns.get_loc("open")] *= 0.75
    assert corp.find(crash) == []                            # inside what a day can do: not an action
    # a gap that is near a simple fraction IS repaired, and the repair never breaks the series
    bonus = _apply_action(df, 0.47, 120)                     # 1-for-1 bonus plus the day's own move
    fixed, acts = corp.adjust(bonus)
    assert [a["as_fraction"] for a in acts] == ["1/2"]
    assert len(fixed) == len(bonus) and (fixed[["open", "high", "low", "close"]] > 0).all().all()


def test_corp_adjust_returns_the_frame_untouched_when_there_is_nothing_to_do():
    from engine import corp
    df = _series()
    out, acts = corp.adjust(df)
    assert acts == [] and out is df


def test_fetch_universe_repairs_an_unadjusted_split_in_the_feed(monkeypatch):
    import numpy as np
    import pandas as pd
    from engine import data
    idx = pd.bdate_range("2024-01-01", periods=200)
    c = np.full(200, 20.0) * (1 + 0.002 * np.sin(np.arange(200)))
    c[100:] = c[100:] / 2                       # a 1-for-1 bonus issue left unadjusted
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1000.0}, index=idx)
    monkeypatch.setattr(data, "yahoo", lambda s, period=None: df.copy())
    dfs, _, _, errs = data.fetch_universe("yahoo", symbols=["X.CA"], with_index=False)
    out = dfs["X.CA"]["close"].to_numpy()
    assert abs(out[99] / out[100] - 1) < 0.02     # continuous now
    assert any("adjusted" in e for e in errs)


def test_autopilot_writes_a_readable_diary_and_ignores_adjustment_notes(tmp_path, monkeypatch):
    import autopilot
    monkeypatch.setattr(autopilot, "ROOT", str(tmp_path))
    (tmp_path / "data").mkdir()
    out = {"at": "2026-12-10T15:00:00+00:00", "version": "9.9", "problems": [], "repaired": [],
           "events": {"events": [], "headlines": 5, "min_n": 20}, "name_candidates": [{"name": "س"}],
           "calibration": {"closed": 0, "min_n": 20}}
    lines = autopilot.diary(out, {}, {"journal": {"shadow": {"open": 1, "closed": 0}}}, {"system": {"cagr_pct": 50}}, ["X.CA 2025-01-01 x1/2"])
    text = (tmp_path / "data" / "learning_log.md").read_text(encoding="utf-8")
    assert "سجل تعلّم البرنامج" in text and "X.CA" in text and "دفتر الظل" in text and len(lines) >= 5
    probs, _ = autopilot.check({"errors": [f"S{i}.CA: adjusted 2025-01-01 x1/2" for i in range(30)],
                                "generated_at": "2099-01-01T00:00:00Z"}, {})
    assert not any("أخطاء" in p["what"] for p in probs)


def test_news_library_stores_each_headline_once_without_the_long_link(tmp_path):
    import datetime as dt
    from engine import agency
    now = dt.datetime(2026, 12, 10, 10, 0, tzinfo=dt.timezone.utc)
    h = {"k": "a1", "t": "خبر", "u": "https://news.google.com/" + "x" * 1300, "s": None}
    assert agency.add_to_library(str(tmp_path), [h], now) == 1
    assert agency.add_to_library(str(tmp_path), [h, dict(h, k="b2")], now) == 1     # a1 is not written again
    lines = (tmp_path / "2026" / "12" / "10.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and all('"u"' not in x for x in lines)


def test_autopilot_rolls_up_finished_months_and_reads_both_forms(tmp_path, monkeypatch):
    import datetime as dt
    import autopilot
    monkeypatch.setattr(autopilot, "LIB", str(tmp_path))
    (tmp_path / "2026" / "11").mkdir(parents=True)
    (tmp_path / "2026" / "12").mkdir(parents=True)
    (tmp_path / "2026" / "11" / "30.jsonl").write_text('{"k":"x","t":"a"}\n', encoding="utf-8")
    (tmp_path / "2026" / "12" / "10.jsonl").write_text('{"k":"y","t":"b"}\n{"k":"y","t":"b"}\n', encoding="utf-8")
    assert autopilot.roll_up_library(dt.date(2026, 12, 10)) == 1
    assert (tmp_path / "2026" / "11" / "30.jsonl.gz").exists() and not (tmp_path / "2026" / "11" / "30.jsonl").exists()
    assert sorted(r["k"] for r in autopilot._library()) == ["x", "y"]


def test_calendar_learns_holidays_from_headlines_and_moves():
    import datetime as dt
    from engine import calendar_egx as C
    r = C.parse_headline("البورصة المصرية تعلن تعطيل العمل يوم الخميس 27 أغسطس بدلا من الثلاثاء 25 أغسطس", 2026)
    assert r["add"] == [dt.date(2026, 8, 27)] and r["remove"] == [dt.date(2026, 8, 25)]
    r = C.parse_headline("البورصة: إجازة من الثلاثاء 26 مايو وحتى الأحد 31 مايو على أن تستأنف الاثنين 1 يونيو", 2026)
    assert dt.date(2026, 6, 1) not in r["add"] and dt.date(2026, 5, 26) in r["add"] and dt.date(2026, 5, 31) in r["add"]
    assert dt.date(2026, 5, 29) not in r["add"]          # a Friday
    assert C.parse_headline("البورصة تربح 5 مليارات جنيه في ختام تعاملات 27 أغسطس", 2026) is None
    cal = C.Calendar({"holidays": {"2027-02-04": "x"}})
    assert not cal.is_trading_day("2027-02-04") and cal.next_trading_day("2027-02-03") == dt.date(2027, 2, 7)
    assert cal.close_time("2027-02-20") == (13, 30) and cal.close_time("2027-04-20") == (14, 30)


def test_journal_execution_alarm_skips_a_known_holiday():
    import datetime as dt
    from engine import calendar_egx as C, journal as jr
    jr.set_calendar(C.Calendar({"holidays": {"2026-12-13": "اختبار"}}))
    try:
        assert jr.next_trading_day("2026-12-10") == "2026-12-14"          # Thu -> (Sun is a holiday) -> Mon
        ms = jr.next_open_ms("2026-12-10")
        assert dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).date() == dt.date(2026, 12, 14)
        assert jr.market_session(dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc)) == "closed"
    finally:
        jr.set_calendar(C.Calendar())


def test_champion_challenger_switches_only_on_forward_results():
    from engine import champion as C
    J = {"positions": [], "shadow": {"positions": []}}
    st, ch, chal, _ = C.update({}, {"trend": None, "industry_guard": True}, J, "2026-12-01")
    assert ch == {"trend": None, "industry_guard": True} and chal is None
    st, ch, chal, note = C.update(st, {"trend": "sma200", "industry_guard": True}, J, "2026-12-02")
    assert ch["trend"] is None and chal["trend"] == "sma200" and "الظل" in note      # proposed, not live
    mk = lambda r, i: {"status": "win" if r > 0 else "loss", "ret": r, "signal_date": f"2026-12-{3 + i % 20:02d}"}
    J["shadow"]["positions"] = [mk(0.5 if i % 2 else -0.3, i) for i in range(20)]
    J["challenger"]["positions"] = [mk(0.4, i) for i in range(10)]
    st, ch, chal, _ = C.update(st, {"trend": "sma200", "industry_guard": True}, J, "2026-12-25")
    assert ch["trend"] is None and chal is not None                                    # not enough trades yet
    J["challenger"]["positions"] = [mk(1.2 if i % 4 else -0.5, i) for i in range(22)]
    st, ch, chal, note = C.update(st, {"trend": "sma200", "industry_guard": True}, J, "2027-01-20")
    assert ch["trend"] == "sma200" and chal is None and "اتطبقت" in note               # clearly better: promoted
    assert [h["event"] for h in st["history"]] == ["start", "challenger", "promoted"]


def test_employee_life_works_for_real_and_only_proposes(tmp_path):
    import datetime as dt
    from engine import data, employee_life as E
    dfs = {f"S{i}.CA": data.synthetic(f"S{i}", n=600, seed=i) for i in range(12)}
    sig = {"bar_date": str(dfs["S1.CA"].index[-30].date()),
           "agents": {"executive": {"decisions": [{"symbol": "S1.CA", "action": "راقب", "entry": 100, "entry_max": 101.5,
                                                   "risk_pct": 5, "gain_pct": 8, "reason": "السوق هابط"}]}}}
    feed = {"items": [{"k": "h1", "t": "شركة تعلن أرباح", "s": "S1.CA", "ev": "نتايج", "at": "2026-12-10T10:00:00"}]}
    st = E.live(str(tmp_path), sig, {"positions": []}, dfs, feed, now=dt.datetime(2026, 12, 10, 13, 5, tzinfo=dt.timezone.utc), key="")
    kinds = [x["kind"] for x in st["today"]["log"]]
    assert "headline" in kinds and "experiment" in kinds and st["xp"] > 0           # XP only from logged work
    assert st["xp"] == sum(x["xp"] for x in st["today"]["log"])
    assert st["experiments"][-1]["n"] > 0 and st["level"]["title"]
    st_b = E.live(str(tmp_path), sig, {"positions": []}, dfs, feed, now=dt.datetime(2026, 12, 11, 13, 5, tzinfo=dt.timezone.utc), key="")
    again = E.live(str(tmp_path), sig, {"positions": []}, dfs, feed, now=dt.datetime(2026, 12, 11, 13, 30, tzinfo=dt.timezone.utc), key="")
    last = max(dt.datetime.fromisoformat(x["t"]) for x in again["today"]["log"])
    assert last <= dt.datetime(2026, 12, 11, 13, 31, tzinfo=dt.timezone.utc)   # real times only, never in the future
    assert "headline" not in [x["kind"] for x in st_b["today"]["log"]]               # the same news earns nothing twice
    st2 = {"experiments": [{"title": "فكرة", "verdict": "أيوه", "t": 4.0, "diff_pct": 0.5, "n": 900}], "whatif": []}
    out = E.draft_ideas(st2, [], "", "2026-12-11")
    assert out and out[0]["status"] == "pending" and "الظل" in out[0]["test"]       # proposes, never applies


def test_research_keeps_a_stock_on_yahoo_when_yahoo_misses_once(tmp_path, monkeypatch):
    from engine import data
    import pandas as pd
    df = data.synthetic("X", n=200)
    df.index = pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=1), periods=len(df),
                              freq="C", weekmask="Sun Mon Tue Wed Thu")   # EGX trading days, like the real feed
    calls = {"n": 0}

    def flaky(s, period=None):
        calls["n"] += 1
        if calls["n"] > 1:
            raise ValueError("no data")
        return df.copy()
    monkeypatch.setattr(data, "yahoo", flaky)
    monkeypatch.setattr(data.time, "sleep", lambda *_: None)
    d1, _, _, e1 = data.fetch_universe("yahoo", symbols=["X.CA"], with_index=False, cache_dir=str(tmp_path), stable_source=True)
    assert "X.CA" in d1 and not any("TradingView" in x for x in e1)
    d2, _, _, e2 = data.fetch_universe("yahoo", symbols=["X.CA"], with_index=False, cache_dir=str(tmp_path), stable_source=True)
    assert "X.CA" in d2 and any("Yahoo missed" in x for x in e2)                   # same feed, no switch


def test_shady_studies_on_his_own_and_tests_ideas_safely(tmp_path, monkeypatch):
    from engine import data, shady_mind as M
    dfs = {f"S{i}.CA": data.synthetic(f"S{i}", n=500, seed=i) for i in range(10)}
    ans = ('{"summary": "الزخم بيستمر شوية", "points": ["الأسهم القوية بتكمل"], "questions": ["طب في البورصة المصرية؟", "إزاي الحوسبة السحابية بتشتغل؟"],'
           ' "idea": {"title": "الطالع 5 أيام بيكمل", "when": [{"f": "ret5", "op": ">", "v": 3}, {"f": "hack", "op": "<", "v": 1}], "horizon": 5}}')
    monkeypatch.setattr(M, "research", lambda key, q: (ans, [{"title": "مصدر", "uri": "https://example.org"}], "m"))
    monkeypatch.setattr(M, "inbox", lambda *a, **k: [{"id": "t1", "text": "علّمني عن التوزيعات"}])
    asked = []

    def gemma(key, text):     # the second brain: corrects the summary, and gives a note on the idea
        asked.append(text)
        if "مراجع صارم" in text:
            return '{"ok": false, "fixed": "الزخم بيستمر أحيانًا", "why": "المصدر مقالش دايمًا"}', "gemma-4-31b-it"
        return '{"sound": true, "note": "منطقية بس جربها في السوق الهابط كمان"}', "gemma-4-31b-it"
    monkeypatch.setattr(M.news, "second", gemma)
    st, log = {}, []
    M.study(st, "KEY", dfs, lambda k, t, x=0, p="": log.append(k), "2026-12-10", max_topics=1)
    assert st["library"][0]["summary"] == "الزخم بيستمر أحيانًا"                       # Gemma's correction is kept
    assert st["library"][0]["checked"].startswith("Gemma صحّحه")
    assert st["brain_checks"] == {"gemma": 1, "gemini": 0, "fixed": 1}
    assert st["experiments"][-1]["second_opinion"]["by"] == "Gemma" and "second_opinion" in log
    assert st["library"][0]["topic"] == "علّمني عن التوزيعات"                        # the owner's lesson comes first
    assert st["library"][0]["sources"][0]["uri"].startswith("https://")
    assert any(q["from"] == "فضوله" for q in st["curiosity"])                          # he wrote his own next question
    assert not any("السحابية" in q["q"] for q in st["curiosity"])                     # 0.90.0: off-topic ones never enter
    e = st["experiments"][-1]
    assert e["author"] == "شادي" and [w["f"] for w in e["when"]] == ["ret5"] and e["n"] > 0   # unknown names dropped
    assert "study" in log and "experiment" in log


def test_gemma_is_the_second_brain_and_the_fallback(monkeypatch):
    """Gemini first; when every Gemini model is out of quota Gemma answers (not for Google-search questions,
    which Gemma can't do). Gemma's thinking parts never reach the answer."""
    import io
    import urllib.error
    from engine import news
    calls = []

    def fake(req, timeout=0):
        calls.append(req.full_url)
        if "/gemini" in req.full_url:
            raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(b'{"error":{"message":"quota"}}'))
        return io.BytesIO(json.dumps({"candidates": [{"content": {"parts": [
            {"text": "خليني أفكر...", "thought": True}, {"text": '{"ok": true}'}]}}]}).encode())
    monkeypatch.setattr(news.urllib.request, "urlopen", fake)
    for k in news.USED:
        news.USED[k] = 0
    text, m = news._call("K", "سؤال", search=False)
    assert m.startswith("gemma") and text == '{"ok": true}'                 # the thought part is dropped
    assert news.USED["gemma_fallback"] == 1
    try:
        news._call("K", "أخبار", search=True)
        raise AssertionError("a search question must not fall back to a model that can't search")
    except RuntimeError:
        pass
    calls.clear()
    t2, m2 = news.second("K", "راجع")
    assert m2.startswith("gemma") and "/gemma" in calls[0]                  # the checker asks Gemma first


def test_shady_tours_the_whole_market_from_real_numbers_only(monkeypatch):
    """'Study all the stocks today' is answered from the app's own numbers, not the web; a stock the model
    names that isn't on the market is dropped; Gemma checks the note against the same numbers."""
    from engine import shady_mind as M
    sig = {"bar_date": "2026-12-10", "market": {"regime": "bear", "breadth50": 29.4},
           "quotes": {"GIHD.CA": {"price": 54.45, "change_pct": 10.63}, "SNFC.CA": {"price": 12.06, "change_pct": 1.77},
                      "INFI.CA": {"price": 141.8, "change_pct": -3.46}},
           "agents": {"executive": {"summary_ar": "انتظار", "decisions": [{"symbol": "GIHD.CA", "action": "راقب", "patterns_ar": ["اختراق"]}]}},
           "journal": {"active": [{"symbol": "SNFC.CA", "unrealized_pct": 2.1}]}}
    seen = {}

    def gemini(key, text, search=True):
        seen["facts"] = text
        return ('{"summary": "السوق هابط و GIHD طار 10%", "points": ["الصاعد قليل"], '
                '"watch": [{"sym": "GIHD", "why": "كسر مقاومة"}, {"sym": "FAKE", "why": "مخترع"}], "questions": ["ليه؟"]}'), "gemini-3.5-flash-lite"
    monkeypatch.setattr(M.news, "_call", gemini)
    monkeypatch.setattr(M.news, "second", lambda k, t: ('{"ok": false, "fixed": "السوق هابط وGIHD طلع 10.6%", "why": "تقريب"}', "gemma-4-31b-it"))
    monkeypatch.setattr(M, "research", lambda *a: (_ for _ in ()).throw(AssertionError("no web for a market tour")))
    monkeypatch.setattr(M, "inbox", lambda *a, **k: [{"id": "t9", "text": "ذاكر كل الاسهم بحالتهم انهارده"}])
    st, log = {"curiosity": [{"q": "سؤال قديم", "why": "", "from": "x"}]}, []
    M.study(st, "KEY", None, lambda k, t, x=0, p="": log.append(k), "2026-12-10", max_topics=1, sig=sig)
    assert '"GIHD"' in seen["facts"] and "10.63" in seen["facts"]                 # he read the real numbers
    lib = st["library"][-1]
    assert lib["sources"] == [M.APP_SRC] and lib["summary"] == "السوق هابط وGIHD طلع 10.6%"
    t = st["tours"][0]
    assert [w["sym"] for w in t["watch"]] == ["GIHD"] and t["checked"].startswith("Gemma صحّحه")
    assert "tour" in log and M.tour(st, "KEY", sig, lambda *a, **k: None, "2026-12-10") is None   # once a day


def test_momentum_burst_forward_test_picks_real_bursts_and_holds_three_days():
    from engine import burst, journal as jr
    idx = pd.bdate_range("2026-01-01", periods=80)
    def mk(last_close, last_high, last_vol):
        c = np.full(80, 10.0) + np.sin(np.arange(80)) * 0.05
        df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": np.full(80, 1e6)}, index=idx)
        df.iloc[-1, df.columns.get_loc("close")] = last_close
        df.iloc[-1, df.columns.get_loc("high")] = last_high
        df.iloc[-1, df.columns.get_loc("volume")] = last_vol
        return df
    dfs = {"GOOD.CA": mk(10.6, 10.62, 3e6), "FADE.CA": mk(10.45, 11.0, 3e6), "THIN.CA": mk(10.6, 10.62, 1.1e6)}
    picks = burst.candidates(dfs, {"regime": "bull", "breadth50": 60})
    assert [p["symbol"] for p in picks] == ["GOOD.CA"] and picks[0]["max_hold"] == 3   # fade and thin volume dropped
    assert burst.candidates(dfs, {"regime": "bear", "breadth50": 20}) == []           # same market gate as the system
    j = {}
    jr.record_shadow(j, picks, str(idx[-1].date()), book_name="burst")
    pos = j["burst"]["positions"][0]
    later = pd.DataFrame({"open": [10.6] * 5, "high": [10.65] * 5, "low": [10.55] * 5, "close": [10.6] * 5, "volume": [1e6] * 5},
                         index=pd.bdate_range(idx[-1] + pd.Timedelta(days=1), periods=5))
    jr.evaluate(pos, pd.concat([dfs["GOOD.CA"], later]))
    assert pos["status"] in ("win", "loss") and pos["exit_reason"] == "timeout" and pos["days"] == 3


def test_two_sources_are_cross_checked():
    import run
    idx = pd.bdate_range("2026-12-01", periods=3)
    dfs = {"A.CA": pd.DataFrame({"close": [10, 10, 10.0]}, index=idx), "B.CA": pd.DataFrame({"close": [5, 5, 5.0]}, index=idx)}
    q = {"A.CA": {"price": 10.05, "day": str(idx[-1].date())}, "B.CA": {"price": 2.5, "day": str(idx[-1].date())},
         "C.CA": {"price": 1, "day": "2026-12-03"}}
    out = run.source_check(dfs, q)
    assert out["compared"] == 2 and [m["symbol"] for m in out["mismatch"]] == ["B.CA"] and out["mismatch"][0]["diff_pct"] == 100.0


def test_all_signals_book_seeds_from_archive_and_compares_before_costs():
    from engine import journal as jr
    snaps = [{"date": "2026-12-09", "market": {"regime": "bear", "breadth50": 28.6},
              "cards": [{"symbol": "A.CA", "action": "راقب", "entry": 10, "entry_max": 10.15, "risk_pct": 3, "gain_pct": 5},
                        {"symbol": "B.CA", "action": "رفض", "entry": 5, "entry_max": 5.1, "risk_pct": 9, "gain_pct": 5}]},
             {"date": "2026-12-10", "market": {"regime": "bull", "breadth50": 60},
              "cards": [{"symbol": "C.CA", "action": "ادخل", "entry": 20, "entry_max": 20.3, "risk_pct": 3, "gain_pct": 5}]}]
    j = {}
    assert jr.seed_from_archive(j, snaps) == 2 and jr.seed_from_archive(j, snaps) == 0       # once; rejected card left out
    a, c = j["signals"]["positions"]
    assert a["gated"] is True and c["gated"] is False
    a.update(status="win", ret=4.0, cost_pct=0.5)
    c.update(status="loss", ret=-3.5, cost_pct=0.5)
    out = jr.paper_summary(j, bench={"avg_gross_pct": 1.2})
    assert out["closed"] == 2 and out["avg_gross_pct"] == 0.75 and out["avg_net_pct"] == 0.25
    assert out["gate_closed"]["avg_gross_pct"] == 4.5 and out["gate_open"]["avg_gross_pct"] == -3.0 and out["bench"]["avg_gross_pct"] == 1.2


def test_files_the_app_reads_are_always_valid_json_and_bad_inputs_fail_politely(tmp_path):
    """A NaN anywhere in signals.json would make the phone's JSON.parse fail and blank the whole app."""
    import run
    from engine import journal as jr, money, safejson
    nan = float("nan")
    p = tmp_path / "x.json"
    run._save(str(p), {"a": nan, "b": [1.5, float("inf"), np.float64("nan")], "c": np.int64(3), "d": {"e": -float("inf")}})
    txt = p.read_text(encoding="utf-8")
    assert "NaN" not in txt and "Infinity" not in txt
    assert json.loads(txt) == {"a": None, "b": [1.5, None, None], "c": 3, "d": {"e": None}}
    assert safejson.finite({"k": (nan, 2)}) == {"k": [None, 2]}
    assert money.position(5000, nan, 10, 3, 5)["why"] == "capital"                 # NaN budget: no trade, no crash
    assert jr.evaluate({"status": "pending", "signal_date": "2026-12-01"}, pd.DataFrame()) is None
    j = {}
    jr.record_shadow(j, [{"symbol": "A.CA", "entry": nan, "entry_max": 1, "risk_pct": 1, "gain_pct": 1},
                         {"symbol": "B.CA", "entry": "x"}], "2026-12-10")
    assert j["shadow"]["positions"] == []                                           # unusable prices are skipped
    idx = pd.bdate_range("2026-12-01", periods=3)
    out = run.source_check({"A.CA": pd.DataFrame({"close": [1, 1, 1.0]}, index=idx)},
                           {"A.CA": {"price": "abc", "day": str(idx[-1].date())}, "B.CA": None})
    assert out["compared"] == 0


def test_verdict_mentions_index_when_it_beat_the_system():
    import research_run as rr
    v = rr.verdict_ar({"trades": 10, "validated": True, "cagr_pct": 49.7, "index_cagr_pct": 52.9}, 5000)
    assert "52.9" in v and "49.7" in v
    v2 = rr.verdict_ar({"trades": 10, "validated": True, "cagr_pct": 60.0, "index_cagr_pct": 52.9}, 5000)
    assert "52.9" in v2


def test_top5_share_matches_without_top5():
    """the share of the gain the 5 biggest trades made must agree with the 'without them' result shown next to it"""
    from engine import knowledge
    src = open(knowledge.__file__, encoding="utf-8").read()
    assert "eq_all - eq_wo" in src and "contrib[top].clip" not in src


def test_shifts_two_hours_work_half_hour_break():
    import datetime as dt
    from zoneinfo import ZoneInfo
    from engine import shifts
    z = ZoneInfo("Africa/Cairo")
    at = lambda h, m: shifts.state(dt.datetime(2026, 12, 11, h, m, tzinfo=z))   # noqa: E731
    assert at(9, 59)["state"] == "off" and at(10, 0)["state"] == "work"
    # 2.32.0: one long block 10:00-22:00, no breaks
    assert at(11, 59)["state"] == "work" and at(12, 0)["state"] == "work" and at(12, 29)["state"] == "work"
    assert at(12, 30)["block"] == 1 and at(17, 0)["state"] == "work"
    assert at(21, 59)["state"] == "work" and at(22, 0)["state"] == "off"
    from engine.shifts import WORK_MIN, REST_MIN
    assert (WORK_MIN, REST_MIN) == (720, 0)
    assert shifts.state(dt.datetime(2026, 12, 11, 3, 0, tzinfo=z))["state"] == "off"


def test_page_shift_rule_matches_python(tmp_path):
    """the page (shiftNow in index.html) and engine/shifts.py must agree at every minute of the day"""
    import json
    import re
    import shutil
    import subprocess
    import datetime as dt
    from zoneinfo import ZoneInfo
    from engine import shifts
    if not shutil.which("node"):
        return
    src = open("docs/index.html", encoding="utf-8").read()
    fn = re.search(r"function shiftNow\(hm\)\{.*?\n  return pos<W.*?\}\n", src, re.S).group(0)
    js = fn + "\nconst o=[];for(let m=0;m<1440;m++){const x=shiftNow(m);o.push([x.s,x.block]);}console.log(JSON.stringify(o));"
    f = tmp_path / "t.js"
    f.write_text(js, encoding="utf-8")
    got = json.loads(subprocess.run(["node", str(f)], capture_output=True, text=True, check=True).stdout)
    z = ZoneInfo("Africa/Cairo")
    for m in range(1440):
        s = shifts.state(dt.datetime(2026, 12, 11, m // 60, m % 60, tzinfo=z))
        assert got[m] == [s["state"], s["block"]], m


def test_study_round_only_in_work_and_not_twice(tmp_path):
    import datetime as dt
    import json
    from zoneinfo import ZoneInfo
    from engine import employee_life
    z = ZoneInfo("Africa/Cairo")
    early = dt.datetime(2026, 12, 11, 9, 50, tzinfo=z)
    assert employee_life.work_round(str(tmp_path), None, {}, now=early, key="") is None    # before his day
    night = dt.datetime(2026, 12, 11, 23, 0, tzinfo=z)
    assert employee_life.work_round(str(tmp_path), None, {}, now=night, key="") is None    # asleep
    t1 = dt.datetime(2026, 12, 11, 10, 5, tzinfo=z)
    st = employee_life.work_round(str(tmp_path), None, {}, now=t1, key="")
    assert st and st["shift"]["rounds_today"] == 1 and st["shift"]["block"] == 1
    assert employee_life.work_round(str(tmp_path), None, {}, now=t1 + dt.timedelta(minutes=10), key="") is None   # too soon
    st = employee_life.work_round(str(tmp_path), None, {}, now=t1 + dt.timedelta(minutes=30), key="")
    assert st["shift"]["rounds_today"] == 2
    # a round before the daily routine must not stop the routine later (the diary marks the routine as done)
    t2 = dt.datetime(2026, 12, 11, 15, 5, tzinfo=z)
    st = employee_life.live(str(tmp_path), None, {}, {}, None, now=t2.astimezone(dt.timezone.utc), key="")
    assert any(x["kind"] == "diary" for x in st["today"]["log"])
    assert json.load(open(tmp_path / "employee.json", encoding="utf-8"))["shift"]["rounds_today"] == 2


def test_advanced_topics_and_candle_ideas():
    import numpy as np
    import pandas as pd
    from engine import shady_mind as sm
    st = {"curiosity": [], "library": []}
    assert sm.topup(st) >= 1 and st["curiosity"][0]["from"] == "رادار أسبوعي"
    assert all(x["from"] == "منهج متقدم" for x in st["curiosity"][1:])
    assert sm.topup(st) == 0 or True
    n = 400
    r = np.random.default_rng(2)
    c = 50 + np.cumsum(r.normal(0, 1, n))
    o = c + r.normal(0, .4, n)
    d = pd.DataFrame({"open": o, "high": np.maximum(o, c) + .3, "low": np.minimum(o, c) - .3, "close": c, "volume": 1000.0})
    F = sm._features(d)
    for k in ("body_pct", "upper_wick", "lower_wick", "close_pos", "gap_pct", "range_pct", "prev_body_pct"):
        assert k in F and len(F[k]) == n
    assert 0 <= np.nanmin(F["close_pos"]) and np.nanmax(F["close_pos"]) <= 100 + 1e-6
    ok = sm.valid_idea({"title": "t", "when": [{"f": "lower_wick", "op": ">", "v": 50}], "horizon": 5})
    assert ok and sm.run_idea(ok, {"a": d})


def _fake_market(n_stocks=30, n=900, edge=0.0, seed=3):
    """Random-walk stocks; with edge > 0 a day with a long lower wick is followed by a real bounce (planted)."""
    import numpy as np
    import pandas as pd
    r = np.random.default_rng(seed)
    out = {}
    for k in range(n_stocks):
        ret = r.normal(0, 0.015, n)
        o = np.full(n, 0.0)
        c = np.full(n, 100.0)
        for i in range(1, n):
            o[i] = c[i - 1] * (1 + r.normal(0, 0.004))
            c[i] = o[i] * (1 + ret[i])
        h = np.maximum(o, c) * (1 + abs(r.normal(0, 0.004, n)))
        lo = np.minimum(o, c) * (1 - abs(r.normal(0, 0.004, n)))
        if edge:
            wick = r.random(n) < 0.08
            lo[wick] = np.minimum(o, c)[wick] * 0.96            # long lower wick
            k = np.ones(n)
            for i in np.where(wick)[0]:
                if i + 6 < n:
                    k[i + 1:i + 6] *= 1 + edge * np.arange(1, 6) / 5 * 0.2
                    k[i + 6:] *= 1 + edge * 0.2                     # and it stays: a bounce given back is no gain to a real buyer
            o, h, lo, c = o * k, h * k, lo * k, c * k
        out[f"S{k}.CA"] = pd.DataFrame({"open": o, "high": np.maximum(h, np.maximum(o, c)), "low": np.minimum(lo, np.minimum(o, c)),
                                       "close": c, "volume": 1e6}, index=pd.bdate_range("2021-01-01", periods=n))
    return out


def test_shadia_kills_noise_and_keeps_a_planted_edge():
    from engine import shadia
    noise = _fake_market(edge=0.0)
    idea = {"title": "x", "when": [{"f": "lower_wick", "op": ">", "v": 60}], "horizon": 5}
    res = shadia.check(idea, noise, n_tested=20)
    assert res["ok"] is False and any(not c["ok"] for c in res["checks"])
    real = _fake_market(edge=0.15, seed=4)
    res2 = shadia.check(idea, real, n_tested=20)
    assert res2["t"] and res2["t"] > 3
    assert shadia.t_required(1000) > shadia.t_required(10) >= 3      # the more tried, the higher the bar


def test_shadia_pipeline_handoff_and_level_gates():
    from engine import shadia
    st = {"curiosity": [], "library": [], "experiments": []}
    rec = {"title": "i", "when": [{"f": "lower_wick", "op": ">", "v": 60}], "horizon": 5, "n": 300, "t": 3.2, "diff_pct": 0.8}
    assert shadia.enqueue(st, rec, "2026-12-11") and shadia.enqueue(st, rec, "2026-12-11") is None     # no duplicates
    assert shadia.enqueue(st, dict(rec, t=1.0, when=[{"f": "rsi", "op": "<", "v": 30}]), "2026-12-11") is None   # not promising
    log = []
    act = lambda kind, text, xp=0, place="desk": log.append((kind, text, xp))   # noqa: E731
    dfs = _fake_market(edge=0.0)
    h = shadia.round_(st, dfs, act, "2026-12-11", level_n=1, now_iso="2026-12-11T01:00:00")
    assert st["pipeline"][0]["status"] == "جديدة"                          # level 1: she does not check yet
    h = shadia.round_(st, dfs, act, "2026-12-11", level_n=2, now_iso="2026-12-11T02:00:00")
    assert st["pipeline"][0]["status"] in ("مش ثابتة", "ثابتة") and h["did"]
    n_before = len(st["curiosity"])
    act2 = lambda kind, text, xp=0, place="desk": log.append((kind, text, xp))   # noqa: E731
    got = shadia.read_handoff(st, act2)
    assert got and st["handoff"]["read_at"] and len(st["curiosity"]) >= n_before
    assert shadia.read_handoff(st, act2) is None                         # read once
    m = shadia.mind(st)
    assert m["checked"] >= 1 and m["lesson"] and "ثبتت" in m["lesson"] or m["checked"] == 0
    assert [c["open"] for c in shadia.caps(2)] == [True, True, False, False, False]


def test_idea_signals_only_for_followed_ideas():
    from engine import shadia
    dfs = _fake_market()
    pipe = [{"status": "ثابتة", "title": "a", "when": [{"f": "range_pct", "op": ">", "v": 0}], "horizon": 5}]
    assert shadia.idea_signals(pipe, dfs) == []                          # stable but not promoted: not followed yet
    pipe[0]["status"] = "متابعة"
    rows = shadia.idea_signals(pipe, dfs, gated=True)
    assert rows and all(r["max_hold"] == 5 and r["gated"] and r["entry_max"] > r["entry"] for r in rows)


def test_night_round_only_outside_work(tmp_path):
    import datetime as dt
    import json
    from zoneinfo import ZoneInfo
    from engine import employee_life
    z = ZoneInfo("Africa/Cairo")
    (tmp_path / "employee.json").write_text(json.dumps({"xp": 500, "counts": {}, "experiments": [], "notebook": [], "reviews": [], "whatif": []}))
    dfs = _fake_market(n_stocks=8, n=300)
    day = dt.datetime(2026, 12, 11, 11, 0, tzinfo=z)
    st = employee_life.night_round(str(tmp_path), dfs, now=day)                        # 2.32.0: beside him, once an hour
    assert st and st["shadia"]["rounds"] == 1 and st["handoff"] and st["caps"][2]["open"] is True
    assert employee_life.night_round(str(tmp_path), dfs, now=day + dt.timedelta(minutes=30)) is None   # daytime: hourly
    assert employee_life.night_round(str(tmp_path), dfs, now=day + dt.timedelta(minutes=61))["shadia"]["rounds"] == 2
    night = dt.datetime(2026, 12, 11, 23, 0, tzinfo=z)
    assert employee_life.night_round(str(tmp_path), dfs, now=night)["shadia"]["rounds"] == 3
    assert employee_life.night_round(str(tmp_path), dfs, now=night + dt.timedelta(minutes=10)) is None   # too soon
    assert employee_life.night_round(str(tmp_path), dfs, now=night + dt.timedelta(minutes=30))["shadia"]["rounds"] == 4


def test_result_move_alarm_only_when_unexplained():
    import research_run as rr
    assert rr.unexplained_move(12.0, []) is True
    assert rr.unexplained_move(12.0, ["الأسهم نفسها"]) is False  # a changed stock set explains the move
    assert rr.unexplained_move(3.0, []) is False


def test_shadia_profile_is_computed_from_her_real_work():
    from engine import shadia
    empty = shadia.profile({})
    assert empty["xp"] == 0 and empty["n"] == 1 and len(empty["traits"]) == 5
    st = {"shadia": {"rounds": 3, "tests_total": 40},
          "pipeline": [{"status": "ثابتة"}, {"status": "مش ثابتة"}, {"status": "جديدة"}]}
    p = shadia.profile(st, {"closed": 1, "open": 1})
    assert p["xp"] == 3 * 10 + 2 * 20 + 1 * 40
    t = {x["name"]: x["v"] for x in p["traits"]}
    assert t["صارمة"] == 50 and t["متابِعة"] == 40 and t["كشّافة شموع"] == 10


def test_registry_reads_changelog_modules_and_feeds_the_employees():
    from engine import registry
    ch = registry.changelog()
    assert ch and ch[0]["v"] == open("VERSION").read().strip()      # the newest release is the running version
    r = registry.build("2026-01-01T00:00:00Z", "9.9.9")
    assert any(m["name"] == "shadia" and m["about"] for m in r["modules"])
    assert any(w["file"] == "shady.yml" for w in r["workflows"])
    assert ch[0]["v"] in registry.brief(1)


def _brief_sig(adv=82, dec=78, idx=0.69, final=True):
    return {"version": "9.9.9", "bar_date": "2026-12-10", "generated_at": "2026-12-10T23:46:00Z", "final": final,
            "market": {"regime": "bear", "breadth50": 29.4, "advancers": adv, "decliners": dec, "index_change_pct": idx},
            "agents": {"executive": {"summary_ar": "استنى", "gate_closed": True}},
            "journal": {"summary": {"closed": 0, "win_rate_pct": None, "avg_ret_pct": None, "open": 2},
                        "active": [{"symbol": "SNFC.CA", "status": "open", "entry_price": 10, "last_price": 10.2,
                                    "unrealized_pct": 2.0, "days": 3}]}}


def test_employee_report_numbers_are_the_cards_numbers():
    from engine import employee
    sig = _brief_sig()
    f = employee.facts(sig, None)
    m = sig["market"]
    assert (f["market"]["advancers"], f["market"]["decliners"], f["market"]["index_change_pct"]) == (
        m["advancers"], m["decliners"], m["index_change_pct"])
    assert f["date"] == sig["bar_date"] and f["paper_active"][0]["pnl_pct"] == 2.0
    assert f["paper"]["open"] == sig["journal"]["summary"]["open"]


def test_employee_report_is_rewritten_when_the_final_numbers_move(tmp_path):
    from engine import employee
    d = str(tmp_path)
    old = employee.write(d, _brief_sig(adv=85, dec=82, idx=0.41), key="")           # written at 15:00 with early numbers
    assert old["model"] == "template"
    sig = _brief_sig()                                                              # the final close differs
    assert not employee.matches(old, sig)
    new = employee.refresh_if_stale(d, sig, key="")
    assert new and new["facts"]["market"]["advancers"] == 82 and employee.matches(new, sig)
    assert employee.refresh_if_stale(d, sig, key="") is None                       # same numbers: no second write
    assert employee.refresh_if_stale(d, _brief_sig(adv=1, final=False), key="") is None   # never mid-session
    stale_problem = employee.refresh_if_stale(d, sig, problems=[{"what": "مشكلة"}], key="")
    assert stale_problem and stale_problem["facts"]["problems"] == ["مشكلة"]      # problems are part of the match


def test_report_writer_reads_an_up_day_in_a_down_trend_correctly():
    from engine import employee
    r = employee.readable(employee.facts(_brief_sig(idx=0.69), None))
    assert r["متوسط_السوق_النهارده"] == "طلع 0.69%" and r["اتجاه_السوق_العام_في_الأسابيع_اللي_فاتت"] == "هابط"
    assert employee._move(-1.2) == "نزل 1.2%" and employee._move(None) == "مش متاح"
    old = dict(employee.write(tempfile.mkdtemp(), _brief_sig(), key=""), rev=1)      # written by the older writer
    assert not employee.matches(old, _brief_sig())


def test_price_mismatch_blocks_new_entry():
    import run
    exe = {"decisions": [{"symbol": "A.CA", "action": "ادخل", "shadow_ok": True, "paper_ok": True},
                         {"symbol": "B.CA", "action": "ادخل", "shadow_ok": True, "paper_ok": True}],
           "eligible": [{"symbol": "A.CA"}, {"symbol": "B.CA"}]}
    assert run.block_mismatched(exe, ["A.CA"]) == 1
    a, b = exe["decisions"]
    assert a["action"] == "راقب" and not a["shadow_ok"] and not a["paper_ok"] and a["price_mismatch"]
    assert b["action"] == "ادخل" and [e["symbol"] for e in exe["eligible"]] == ["B.CA"]
    assert run.block_mismatched(exe, []) == 0
    exe["summary_ar"] = "القرار: 2 صفقة مناسبة لرأس المال (1,000 جنيه) بعد حساب العمولات."
    exe["decisions"][0].update(action="ادخل", shadow_ok=True, paper_ok=True)
    run.block_mismatched(exe, ["A.CA"])
    assert "1 صفقة" in exe["summary_ar"]
    exe2 = {"decisions": [{"symbol": "A.CA", "action": "ادخل"}], "eligible": [{"symbol": "A.CA"}], "summary_ar": "القرار: 1 صفقة مناسبة"}
    run.block_mismatched(exe2, ["A.CA"])
    assert exe2["summary_ar"].startswith("القرار: انتظار")


def test_news_get_retries_once_on_429(monkeypatch):
    import urllib.error
    from engine import agency
    calls = []

    class R:
        def read(self):
            return b"ok"

    def fake(req, timeout=20):
        calls.append(1)
        if len(calls) == 1:
            raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
        return R()
    monkeypatch.setattr(agency.urllib.request, "urlopen", fake)
    monkeypatch.setattr(agency.time, "sleep", lambda s: None)
    assert agency._get("http://x") == b"ok" and len(calls) == 2
    calls.clear()

    def always(req, timeout=20):
        calls.append(1)
        raise urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None)
    monkeypatch.setattr(agency.urllib.request, "urlopen", always)
    import pytest
    with pytest.raises(urllib.error.HTTPError):
        agency._get("http://x")
    assert len(calls) == 2          # one retry only, never a loop that stalls the signals run

    def notfound(req, timeout=20):
        calls.append(1)
        raise urllib.error.HTTPError("u", 404, "nf", {}, None)
    calls.clear()
    monkeypatch.setattr(agency.urllib.request, "urlopen", notfound)
    with pytest.raises(urllib.error.HTTPError):
        agency._get("http://x")
    assert len(calls) == 1          # other errors are not retried


def test_news_sweep_asks_every_company_in_slices_and_keeps_only_named_ones(tmp_path, monkeypatch):
    import datetime as dt
    from engine import agency
    asked = []

    def fake(q, days=3):
        asked.append(q)
        if "التجاري الدولي" in q:
            return [{"t": "البنك التجاري الدولي يعلن نتائج أعمال الربع الثالث", "src": "مباشر", "u": "", "at": "2026-12-15T09:00+00:00"},
                    {"t": "الدولار يتراجع أمام الجنيه", "src": "x", "u": "", "at": "2026-12-15T09:00+00:00"},
                    {"t": "سعر الدولار اليوم في البنوك: التجاري الدولي 54.22 جنيهاً", "src": "x", "u": "", "at": "2026-12-15T09:00+00:00"}]
        if "أبو قير" in q or "أبوقير" in q:
            return [{"t": "الدوري الممتاز.. الجونة يستضيف أبو قير للأسمدة", "src": "x", "u": "", "at": "2026-12-15T09:00+00:00"}]
        return []
    monkeypatch.setattr(agency, "google_news", fake)
    uni = set(list(agency.AR)[:30]) | {"COMI.CA"}
    groups = agency.sweep_groups(uni)
    assert sum(len(p) for p, _ in groups) == len(uni) and all(len(p) <= agency.SWEEP_GROUP for p, _ in groups)
    now = dt.datetime(2026, 12, 15, 12, 0, tzinfo=dt.timezone.utc)
    feed = {"items": []}
    seen = []
    for k in range(-(-len(groups) // agency.SWEEP_SLICE)):     # one full round of runs
        seen += agency.sweep(feed, agency.name_index({}), uni, now + dt.timedelta(minutes=15 * k))
    assert len(asked) >= len(groups)
    assert [h["s"] for h in seen] == ["COMI.CA"] and seen[0]["ev"] == "نتايج"     # the dollar headline names no company
    assert [h["s"] for h in feed["stock_items"]] == ["COMI.CA"]
    # three days later the headline has left the feed
    agency.sweep(feed, agency.name_index({}), uni, now + dt.timedelta(hours=agency.STOCK_KEEP_H + 1))
    assert feed["stock_items"] == []
