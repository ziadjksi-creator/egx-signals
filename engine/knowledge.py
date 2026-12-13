"""Pattern knowledge base and system backtest.

1. Every stock-day gets the same trade (enter next open, stop 1.5 ATR, target min(2.5 ATR, 10%), max 10 days),
   so a pattern's result = the average of the days it fired, and the baseline = all liquid stock-days.
2. A pattern's edge = its trades minus the SAME-DAY market baseline (removes market drift and inflation).
   t-stats are clustered by date (many stocks fire on the same day), which is conservative.
3. History is split in time: first 70% = in-sample (IS), last 30% = out-of-sample (OOS).
   Patterns are chosen on IS only; OOS checks they still work. The full 3-agent system is then
   run on OOS with IS-only knowledge and compared with random stock picks on the same days.
"""
import math
from collections import defaultdict
import numpy as np
import pandas as pd
from .backtest import _sim, _sim_managed
from .features import NAMES, compute
from .strategy import FEE_PCT_PER_SIDE, REAL_EXTRA_RT_PCT, regime_series
from . import money

MAX_HOLD = 10
JUMP_UP, JUMP_DOWN = 1.45, 0.65   # beyond any EGX daily limit: unadjusted corporate action or bad data
DEDUPE = 5        # same pattern on the same stock within 5 bars counts once
MIN_PRICE = 0.1   # EGP
LIQ_PCT = 0.3     # keep the 70% most traded stocks each day
MAX_POS = 2
GATE_BREADTH = 0.35
MAX_GAP = 0.015    # executive rule: skip the trade if it opens more than 1.5% above the signal close



LUCK_MISS = 0.10   # luck test: share of signals randomly missed per run (path dependence of the result)

def exits(c, atr):
    """Stop/target distances in % (same model as the live analyst)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        risk = 1.5 * atr / c * 100
        gain = np.minimum(2.5 * atr, 0.10 * c) / c * 100
    return risk, gain


def prepare(sym, df):
    d, flags, _, _ = compute(df)
    st = {"sym": sym, "dates": d.index, "flags": flags,
          "value": d["value_avg20"].to_numpy(float),
          "above50": np.where(d["sma50"].notna(), (d["close"] > d["sma50"]).astype(float), np.nan)}
    for k in ("open", "high", "low", "close", "atr", "sma50", "sma100", "sma200", "rsi", "vol_ratio", "tscan"):
        st[k] = d[k].to_numpy(float)
    st["volume"] = d["volume"].to_numpy(float) if "volume" in d else np.full(len(d), np.nan)
    return st


def market(stocks):
    """Liquidity rank, equal-weight index of liquid stocks, regime and breadth for every date."""
    val = pd.DataFrame({s["sym"]: pd.Series(s["value"], index=s["dates"]) for s in stocks}).sort_index()
    close = pd.DataFrame({s["sym"]: pd.Series(s["close"], index=s["dates"]) for s in stocks}).reindex(val.index)
    above = pd.DataFrame({s["sym"]: pd.Series(s["above50"], index=s["dates"]) for s in stocks}).reindex(val.index)
    liq = val.rank(axis=1, pct=True)
    rets = (close / close.shift(1) - 1).where(liq.shift(1) >= LIQ_PCT)
    ew = 1000.0 * (1 + rets.mean(axis=1, skipna=True).fillna(0.0)).cumprod()
    regime = regime_series(pd.DataFrame({"close": ew}))
    breadth = above.where(liq >= LIQ_PCT).mean(axis=1, skipna=True)
    # panic rebound: breadth collapsed below 15% within the last 10 days and has since recovered 10 points
    lo = breadth.rolling(10, min_periods=3).min()
    rebound = (lo < 0.15) & (breadth >= lo + 0.10)
    # 1.4.0 market trend gate: the equal-weight index above its own 200-day average (known at that close)
    sma_ew = ew.rolling(200, min_periods=150).mean()
    ew_up = (ew > sma_ew) | sma_ew.isna()   # too little history: no opinion
    return {"liq": liq, "ew": ew, "regime": regime, "breadth": breadth, "rebound": rebound, "ew_up": ew_up}


BAD_JUMPS = 5   # this many impossible one-day moves = the price history itself can't be trusted


def jump_mask(o, c):
    """Days whose open or close moved beyond any EGX daily limit versus the previous close."""
    o, c = np.asarray(o, float), np.asarray(c, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = np.r_[np.nan, c[1:] / c[:-1]]
        g1 = np.r_[np.nan, o[1:] / c[:-1]]
    return (r1 > JUMP_UP) | (r1 < JUMP_DOWN) | (g1 > JUMP_UP) | (g1 < JUMP_DOWN)


def day_returns(st, liq_col, fee):
    o, h, l, c = st["open"], st["high"], st["low"], st["close"]
    n = len(c)
    ret, jx = np.full(n, np.nan), np.full(n, -1)
    risk, gain = exits(c, st["atr"])
    liq = liq_col.reindex(st["dates"]).to_numpy(float)
    for i in range(n - 1):
        if not (risk[i] > 0) or c[i] < MIN_PRICE or not (liq[i] >= LIQ_PCT):
            continue
        r, j = _sim(o, h, l, c, i, risk[i], gain[i], MAX_HOLD, fee)
        if r is not None:
            ret[i], jx[i] = r, j
    # a one-day move far beyond EGX's daily price limits is a corporate action the data didn't adjust (bonus
    # shares, reverse split, nominal-value change) or a bad tick: no trade may span it, and the averages are
    # mixed up for a while after it, so no signal in the 60 sessions that follow either
    jump = jump_mask(o, c)
    for k in np.flatnonzero(jump):
        ret[max(0, k - MAX_HOLD - 6):k + 60] = np.nan
    st["jumps"] = [str(st["dates"][k].date()) for k in np.flatnonzero(jump)]
    st["ret"], st["jx"], st["risk"], st["gain"] = ret, jx, risk, gain
    st["valid"] = ~np.isnan(ret)
    st["gap_ok"] = np.r_[o[1:] <= c[:-1] * (1 + MAX_GAP), False]


def _stats(rets, excess, dates):
    n = len(rets)
    if n == 0:
        return {"n": 0}
    per_date = pd.Series(excess, index=dates).groupby(level=0).mean()
    nd, sd = len(per_date), per_date.std(ddof=1)
    t = per_date.mean() / (sd / math.sqrt(nd)) if nd >= 5 and sd > 0 else None
    return {"n": int(n), "n_dates": int(nd), "win_rate_pct": round(float((rets > 0).mean() * 100), 1),
            "avg_ret_pct": round(float(rets.mean()), 3), "edge_pct": round(float(excess.mean()), 3),
            "t": round(float(t), 2) if t is not None else None}


def _dedupe(idx, gap=DEDUPE):
    out, last = [], -10**9
    for i in idx:
        if i - last >= gap:
            out.append(i)
            last = i
    return np.asarray(out, dtype=int)


def _p_upper(t):
    """One-sided p-value of a t-stat (normal approximation; samples here are large)."""
    return 0.5 * math.erfc(t / math.sqrt(2)) if t is not None else 1.0


def pattern_table(stocks, base, split, fdr_q=0.10):
    """Per-pattern stats before/after `split` and the selection rule (chosen on data before `split` only).
    fdr_ok: survives a Benjamini-Hochberg false-discovery check across all bullish patterns tested,
    because with 40+ patterns a few look good by luck alone."""
    patterns = []
    for name, (ar, group, direction) in NAMES.items():
        R, D = [], []
        for st in stocks:
            idx = _dedupe(np.flatnonzero(st["flags"][name] & st["valid"]))
            if len(idx):
                R.append(st["ret"][idx])
                D.append(st["dates"][idx])
        rets = np.concatenate(R) if R else np.array([])
        dts = pd.DatetimeIndex(np.concatenate([x.values for x in D])) if D else pd.DatetimeIndex([])
        ex = rets - base.reindex(dts).to_numpy() if len(rets) else rets
        m_is, m_oos = dts < split, dts >= split
        rec = {"name": name, "ar": ar, "group": group, "direction": direction,
               "is": _stats(rets[m_is], ex[m_is], dts[m_is]),
               "oos": _stats(rets[m_oos], ex[m_oos], dts[m_oos]),
               "full": _stats(rets, ex, dts)}
        I, O = rec["is"], rec["oos"]
        it, ot = I.get("t") or 0, O.get("t") or 0
        if direction > 0:
            rec["is_selected"] = bool(I["n"] >= 100 and I["edge_pct"] > 0 and it >= 2)
            rec["validated"] = bool(rec["is_selected"] and O["n"] >= 30 and O["edge_pct"] > 0 and ot >= 1)
            rec["confidence"] = "قوي" if rec["validated"] and ot >= 2 else ("متوسط" if rec["validated"] else "")
        elif direction < 0:
            rec["is_selected"] = bool(I["n"] >= 100 and I["edge_pct"] < 0 and it <= -2)
            rec["validated"] = bool(rec["is_selected"] and O["n"] >= 30 and O["edge_pct"] < 0)
            rec["confidence"] = "تحذير مؤكد" if rec["validated"] else ""
        else:
            rec["is_selected"] = rec["validated"] = False
            rec["confidence"] = ""
        patterns.append(rec)
    bulls = sorted([p for p in patterns if p["direction"] > 0 and p["is"]["n"] >= 100],
                   key=lambda p: _p_upper(p["is"].get("t")))
    m, cut = len(bulls), 0
    for k, p in enumerate(bulls, 1):
        if _p_upper(p["is"].get("t")) <= k / m * fdr_q:
            cut = k
    ok = {p["name"] for p in bulls[:cut]}
    for p in patterns:
        p["fdr_ok"] = bool(p["name"] in ok and p["is"]["edge_pct"] > 0)
    return patterns


def build_kb(stocks, mkt, fee=FEE_PCT_PER_SIDE):
    for st in stocks:
        day_returns(st, mkt["liq"][st["sym"]], fee)
    all_ret = pd.concat([pd.Series(st["ret"][st["valid"]], index=st["dates"][st["valid"]]) for st in stocks])
    base = all_ret.groupby(level=0).mean()
    dates = base.index.sort_values()
    split = dates[int(len(dates) * 0.7)]
    period_base = {"is": all_ret[all_ret.index < split], "oos": all_ret[all_ret.index >= split]}
    patterns = pattern_table(stocks, base, split)
    patterns.sort(key=lambda p: (p["validated"], p["direction"] > 0, (p["oos"].get("edge_pct") or -99)), reverse=True)
    return {"split_date": str(split.date()), "period": {"start": str(dates[0].date()), "end": str(dates[-1].date())},
            "baseline": {k: {"n": int(len(v)), "avg_ret_pct": round(float(v.mean()), 3) if len(v) else None,
                             "win_rate_pct": round(float((v > 0).mean() * 100), 1) if len(v) else None}
                         for k, v in period_base.items()},
            "patterns": patterns, "_base": base, "_split": split}


def _candidates(stocks, kb, gap_rule=True, end=None, only=None, trend=None, scores=None):
    """Every OOS day (from the KB split up to `end`): the stocks the analyst would rank (IS-selected patterns,
    no recent bearish veto, stop <= 8%, reward/risk >= 1.5), plus the pool of all tradable stock-days for the
    random benchmark. only: restrict to a subset of pattern names (e.g. the FDR survivors).
    trend: 'sma200' / 'sma100' = only stocks closing above that average (the stock's own uptrend).
    scores: {symbol: array} = rank by these (e.g. the confidence model) instead of the pattern edges."""
    split = kb["_split"]
    sel = {p["name"]: p["is"]["edge_pct"] for p in kb["patterns"]
           if p["direction"] > 0 and p["is_selected"] and (only is None or p["name"] in only)}
    bear = [p["name"] for p in kb["patterns"] if p["direction"] < 0 and p["is_selected"]]
    cands, pool = defaultdict(list), defaultdict(list)
    for si, st in enumerate(stocks):
        n = len(st["close"])
        oos = np.asarray(st["dates"] >= split)
        if end is not None:
            oos = oos & np.asarray(st["dates"] < end)
        if gap_rule:
            oos = oos & st["gap_ok"]
        for i in np.flatnonzero(st["valid"] & oos):
            pool[st["dates"][i]].append(st["ret"][i])
        if not sel:
            continue
        score, cnt = np.zeros(n), np.zeros(n)
        for name, e in sel.items():
            f = st["flags"][name]
            score += f * e
            cnt += f
        b = np.zeros(n, bool)
        for name in bear:
            b |= st["flags"][name]
        recent = b | np.r_[False, b[:-1]] | np.r_[False, False, b[:-2]]
        with np.errstate(invalid="ignore", divide="ignore"):
            ok = st["valid"] & oos & (cnt > 0) & ~recent & (st["risk"] <= 8) & (st["gain"] / st["risk"] >= 1.5)
            if trend:
                ok = ok & (st["close"] > st[trend])  # NaN (too little history) -> False
        for i in np.flatnonzero(ok):
            # same ranking as the live analyst: sum of the patterns' edges, +0.1 per extra pattern,
            # ties broken by liquidity (the more traded stock fills closer to the planned price)
            tie = 1e-6 * math.log10(max(float(st["value"][i]) if st["value"][i] == st["value"][i] else 1.0, 1.0))
            sc = scores[st["sym"]][i] if scores is not None else score[i] + 0.1 * (cnt[i] - 1)
            cands[st["dates"][i]].append((sc + tie, si, i))
    return {"cands": cands, "pool": pool, "sel": sel, "bear": bear, "end": end, "trend": trend}


def _allocate(stocks, mkt, kb, C, max_pos=MAX_POS, fee=FEE_PCT_PER_SIDE, capital=None, slippage=0.0,
              risk_cap=None, min_ratio=None, kill_dd=None, industry=None, jitter=None, gate=True):
    """Walk the OOS days in time order, booking exits before each day's decisions.
    Each new position gets account/max_pos (rebalanced on the current realized account), limited by free cash.
    capital=None: reference model (fixed % fee, fractional amounts).
    capital=EGP: real Thndr costs on the actual amount, whole shares, optional 2% risk cap,
    fee filter (target >= min_ratio x cost) and circuit breaker — the same rules as the live executive."""
    base = kb["_base"]
    start = float(capital or 1.0)
    cash = start
    open_ = [None] * max_pos
    brk = money.Breaker(kill_dd) if kill_dd else None
    rng = np.random.default_rng(jitter) if jitter is not None else None  # luck test: random missed signals
    trades, curve = [], []

    def equity():
        return cash + sum(p["value"] for p in open_ if p)

    def book(k):
        nonlocal cash
        p = open_[k]
        cash += p["value"] + p["pnl"]
        open_[k] = None
        curve.append((p["exit"], equity()))
        if brk:
            brk.update(p["exit"], equity())

    for t in sorted(C["cands"]):
        for k in sorted(range(max_pos), key=lambda k: open_[k]["exit"] if open_[k] else t):
            if open_[k] and open_[k]["exit"] <= t:
                book(k)
        if brk and brk.blocked(t):
            continue
        reg, br = mkt["regime"].get(t, "unknown"), mkt["breadth"].get(t, np.nan)
        if gate and reg == "bear" and br < GATE_BREADTH:
            if not (C.get("rebound") and bool(mkt.get("rebound", {}).get(t, False))):
                continue  # executive: no new longs in a falling, narrow market (unless a tested panic rebound)
        if gate and C.get("trend_gate", True) and not bool(mkt.get("ew_up", {}).get(t, True)):
            continue  # executive (1.4.0): no new longs while the market index is under its 200-day average
        held = {p["sym"] for p in open_ if p}
        inds = {industry.get(p["sym"]) for p in open_ if p} - {None} if industry else set()
        day = C["cands"][t]
        if rng is not None:   # luck test: each signal is missed with 10% chance (an order that didn't fill)
            day = [c for c in day if rng.random() >= LUCK_MISS]
        keys = [c[0] for c in day]
        for _, cand in sorted(zip(keys, day), key=lambda kc: kc[0], reverse=True):
            free = [k for k in range(max_pos) if open_[k] is None]
            if not free:
                break
            sc, si, i = cand[:3]
            st = stocks[si]
            if st["sym"] in held or (industry and industry.get(st["sym"]) in inds):
                continue  # one position per stock, and (optionally) per industry
            if C.get("corr") is not None and held:  # correlation guard: skip a stock that moves with one we hold
                R = C["corr"]
                win = R.loc[:t].iloc[-61:-1]
                if st["sym"] in win and any(h_ in win and win[st["sym"]].corr(win[h_]) > C.get("corr_max", 0.7) for h_ in held):
                    continue
            if len(cand) > 3:  # exit-parameter variant: its own return, exit bar, stop and target
                base_r, j, risk_i, gain_i = float(cand[3]), int(cand[4]), float(cand[5]), float(cand[6])
            else:
                base_r, j, risk_i, gain_i = float(st["ret"][i]), int(st["jx"][i]), float(st["risk"][i]), float(st["gain"][i])
            eq = equity()
            budget = min(eq / max_pos, cash)
            if C.get("sizes") is not None:  # bet sizing (meta-labeling): stronger setups get a bigger slice
                budget = min(budget * float(C["sizes"][st["sym"]][i]), cash)
            gross = base_r + 2 * fee
            if capital:
                adv = float(st["value"][i]) if st["value"][i] == st["value"][i] else None
                pos = money.position(eq, budget, st["open"][i + 1], risk_i, gain_i,
                                     risk_cap, min_ratio, slippage, adv=adv)
                if not pos["ok"]:
                    continue
                r, value, cost = gross - pos["cost_pct"], pos["value"], pos["cost_pct"]
            else:
                r, value, cost = base_r, budget, 2 * fee
            if value <= 0:
                continue
            k = free[0]
            cash -= value
            open_[k] = {"exit": st["dates"][j], "value": value, "pnl": value * r / 100, "sym": st["sym"]}
            held.add(st["sym"])
            if industry and industry.get(st["sym"]):
                inds.add(industry[st["sym"]])
            trades.append({"date": t, "exit": st["dates"][j], "symbol": st["sym"], "ret": float(r),
                           "base_ret": base_r, "gross": float(gross), "cost": float(cost), "value": float(value),
                           "weight": float(value / eq) if eq > 0 else 0.0, "price": float(st["close"][i]),
                           "excess": float(base_r - base.get(t, np.nan)), "slot": k, "regime": reg,
                           "risk": risk_i, "gain": gain_i, "_si": si, "_i": int(i), "_j": j})
    for k in sorted(range(max_pos), key=lambda k: open_[k]["exit"] if open_[k] else pd.Timestamp.max):
        if open_[k]:
            book(k)
    curve.sort(key=lambda x: x[0])
    return {"trades": trades, "curve": curve, "start": start, "final": cash,
            "pauses": [(str(a), str(b)) for a, b in (brk.pauses if brk else [])]}


def mtm_curve(stocks, trades, start, dates):
    """The account valued at every session's close (mark-to-market), not only when a trade is closed.
    _allocate books a position at its cost until it exits, so its curve moves only on exit days: a trade that
    fell 8% and then recovered never showed up as a fall, which made the drawdown look smaller and the Sharpe
    (computed on those few exit points as if they were daily) look better than the account really was.
    Here each open position is worth its value x (close / entry open) minus the entry half of its cost, and a
    closed one adds its booked P&L from its exit day on. Returns (equity Series, invested-share Series)."""
    dates = pd.DatetimeIndex(dates)
    n = len(dates)
    pnl, inv = np.zeros(n), np.zeros(n)
    for x in trades:
        st = stocks[x["_si"]]
        i, j = x["_i"], x["_j"]
        if i + 1 >= len(st["close"]):
            continue
        e0 = float(st["open"][i + 1])
        value, r, cost = float(x["value"]), float(x["ret"]), float(x["cost"])
        ex = int(np.searchsorted(dates, st["dates"][j]))
        if ex < n:
            pnl[ex:] += value * r / 100
        if not (e0 > 0):
            continue
        for b in range(i + 1, j):   # sessions the position is open at the close (exit day is booked above)
            k = int(np.searchsorted(dates, st["dates"][b]))
            if k >= n or dates[k] != st["dates"][b]:
                continue
            c = float(st["close"][b])
            if c == c and c > 0:
                unreal = value * (c / e0 - 1) - value * cost / 200
                pnl[k] += unreal
                inv[k] += value + unreal
    # a session with no stock data for an open position keeps the previous mark (rare: suspended stock)
    eq = pd.Series(start + pnl, index=dates)
    return eq, pd.Series(inv, index=dates) / eq.where(eq > 0)


def _mtm_stats(eq, exposure):
    """Drawdown, Sharpe above the bank rate and average invested share, all from the daily marked curve."""
    v = eq.to_numpy(float) / float(eq.iloc[0]) if len(eq) else np.array([])
    if len(v) < 2:
        return {}
    dd = float((v / np.maximum.accumulate(v) - 1).min() * 100)
    dr = v[1:] / v[:-1] - 1
    exr = dr - (1.20 ** (1 / 248) - 1)
    out = {"mtm_max_drawdown_pct": round(dd, 1),
           "sharpe": round(float(exr.mean() / exr.std(ddof=1) * math.sqrt(248)), 2) if exr.std(ddof=1) > 0 else None,
           "sharpe_basis": "daily_mtm",
           "exposure_pct": round(float(np.nanmean(exposure.to_numpy(float))) * 100, 1)}
    return out


def system_backtest(stocks, mkt, kb, fee=FEE_PCT_PER_SIDE, max_pos=MAX_POS, n_random=300, seed=7, gap_rule=True,
                    capital=None, slippage=0.0, risk_cap=None, min_ratio=None, kill_dd=None, cands=None, industry=None,
                    jitter=None, gate=True):
    """Run Scout -> Analyst -> Executive on the OOS period using ONLY in-sample knowledge.
    gap_rule: apply the live entry rule (no entry if the open is >1.5% above the signal close) to the system
    AND to the random benchmark, so both face the same fills.
    Selection skill (edge, t, beats-random) is measured on reference-fee returns, so it doesn't depend on the
    account size; returns, CAGR and drawdown use the money model (see _allocate)."""
    split = kb["_split"]
    C = cands or _candidates(stocks, kb, gap_rule)
    A = _allocate(stocks, mkt, kb, C, max_pos, fee, capital, slippage, risk_cap, min_ratio, kill_dd, industry, jitter, gate)
    trades = A["trades"]
    res = {"max_positions": max_pos, "selected_patterns": len(C["sel"]), "veto_patterns": len(C["bear"]),
           "oos_start": str(split.date()),
           "entry_rule": "skip if open > close +1.5%" if gap_rule else "always enter at open",
           "money": {"capital": capital, "slots": max_pos, "slippage_pct": slippage, "risk_cap": risk_cap,
                     "min_gain_cost": min_ratio, "kill_dd": kill_dd, "trend": C.get("trend"),
                     "industry_guard": bool(industry), "cost_model": "thndr" if capital else f"fixed {fee}%/side"}}
    if not trades:
        res.update({"trades": 0, "validated": False})
        return res
    rets = np.array([x["ret"] for x in trades])
    base_rets = np.array([x["base_ret"] for x in trades])
    ex = np.array([x["excess"] for x in trades])
    dts = pd.DatetimeIndex([x["date"] for x in trades])
    s = _stats(base_rets, ex, dts)
    eq = np.array([e for _, e in A["curve"]]) / A["start"]
    dd = float((eq / np.maximum.accumulate(np.r_[1.0, eq])[1:] - 1).min() * 100) if len(eq) else 0.0
    total = (A["final"] / A["start"] - 1) * 100
    ew = mkt["ew"]
    end = C.get("end") or ew.index[-1]
    win = ew.loc[(ew.index >= split) & (ew.index <= end)]
    end = min(end, ew.index[-1])
    years = max((end - split).days / 365.25, 1e-9)
    bh = (win.iloc[-1] / win.iloc[0] - 1) * 100 if len(win) > 1 else 0.0
    rng = np.random.default_rng(seed)
    pool = C["pool"]
    rand_means = []
    for _ in range(n_random):
        rand_means.append(np.mean([rng.choice(pool[t]) for t in dts if pool[t]]))
    pct = float((np.array(rand_means) < base_rets.mean()).mean() * 100)
    res.update({"trades": s["n"], "win_rate_pct": round(float((rets > 0).mean() * 100), 1),
                "avg_ret_pct": round(float(rets.mean()), 3), "avg_cost_pct": round(float(np.mean([x["cost"] for x in trades])), 3),
                "avg_value_egp": round(float(np.mean([x["value"] for x in trades])), 1) if capital else None,
                "reference_avg_ret_pct": s["avg_ret_pct"],
                "edge_pct": s["edge_pct"], "t": s["t"], "total_return_pct": round(total, 1),
                "cagr_pct": round(((1 + total / 100) ** (1 / years) - 1) * 100, 1), "max_drawdown_pct": round(dd, 1),
                "years": round(years, 2), "index_buy_hold_pct": round(float(bh), 1),
                "index_cagr_pct": round(((1 + bh / 100) ** (1 / years) - 1) * 100, 1),
                "random_avg_ret_pct": round(float(np.mean(rand_means)), 3), "beats_random_pct": round(pct, 1),
                "trades_per_month": round(s["n"] / max((end - split).days / 30.44, 1e-9), 2),
                "breaker_pauses": A["pauses"],
                "trade_list": [{"d": str(x["date"].date()), "x": str(x["exit"].date()), "s": x["symbol"],
                                "r": round(x["ret"], 3), "g": round(x["gross"], 3),
                                "w": round(x["weight"], 3), "p": round(x["price"], 3), "k": round(x["risk"], 2),
                                "t": round(x["gain"], 2)} for x in trades],
                "recent_trades": [{"date": str(x["date"].date()), "symbol": x["symbol"], "ret": round(x["ret"], 2)}
                                  for x in trades[-15:]]})
    gains, losses = rets[rets > 0].sum(), -rets[rets < 0].sum()
    res["profit_factor"] = round(float(gains / losses), 2) if losses > 0 else None
    res["expectancy_pct"] = round(float(rets.mean()), 3)
    res["avg_win_pct"] = round(float(rets[rets > 0].mean()), 2) if (rets > 0).any() else None
    res["avg_loss_pct"] = round(float(rets[rets < 0].mean()), 2) if (rets < 0).any() else None
    # max_drawdown_pct above is the REALIZED curve (moves on exit days only). It stays the measure the research
    # compares variants on, so this change of measurement doesn't silently change which rules get picked.
    # What the account really went through is the daily marked curve: its drawdown, its Sharpe (above the
    # bank rate, 248 EGX sessions) and how much of the money was invested on average.
    res["realized_max_drawdown_pct"] = round(dd, 1)
    days = ew.index[(ew.index >= split) & (ew.index <= end)]
    if len(days) > 20:
        meq, mexp = mtm_curve(stocks, trades, A["start"], days)
        res.update(_mtm_stats(meq, mexp))
        cs = meq / A["start"]
    else:
        cs = None
    # month-end account value (1.0 at the start of the test): what the overfitting checks compare across variants
    # (marked to market, so a variant can't look steadier just because its losers were still open at month-end)
    if cs is not None and len(cs):
        months = pd.period_range(split, end, freq="M")
        me = cs.groupby(cs.index.to_period("M")).last().reindex(months).ffill().fillna(1.0)
        res["monthly_eq"] = [[str(k), round(float(v), 5)] for k, v in me.items()]
        # the share of the account invested, month by month: the rest sat idle as cash (and earned nothing here)
        if len(days) > 20:
            mx = mexp.reindex(cs.index).fillna(0).clip(0, 1)
            res["monthly_exp"] = [[str(k), round(float(v), 4)] for k, v in
                                  mx.groupby(mx.index.to_period("M")).mean().reindex(months).fillna(0).items()]
    # how much of the result comes from a handful of trades: the account compounded without the 5 biggest winners
    contrib = np.array([x["ret"] / 100 * x["weight"] for x in trades])
    top = np.argsort(-contrib)[:5]
    rest = np.delete(contrib, top)
    eq_wo = float(np.prod(1 + rest)) if len(rest) else 1.0
    # the product of per-trade contributions ignores overlap between the open slots (it read 432% where the real
    # account made 415%): scale by the real account result so "without the top 5" is compared on the same base
    _eq_prod = float(np.prod(1 + contrib)) if len(contrib) else 1.0
    if _eq_prod > 0 and total is not None and (1 + total / 100) > 0:
        eq_wo = eq_wo * (1 + total / 100) / _eq_prod
    res["without_top5"] = {"total_pct": round((eq_wo - 1) * 100, 1),
                           "cagr_pct": round((eq_wo ** (1 / years) - 1) * 100, 1) if eq_wo > 0 else -100.0}
    res["top_trades"] = [{"date": str(trades[i]["date"].date()), "symbol": trades[i]["symbol"],
                          "ret": round(trades[i]["ret"], 1), "gross": round(trades[i]["gross"], 1)} for i in top]
    # share of the compounded gain the 5 biggest trades produced (the same arithmetic as without_top5 above, so the
    # two numbers shown together agree: a plain sum of contributions said 3% while removing them cut 415% to 345%)
    eq_all = 1 + total / 100 if total is not None else _eq_prod
    res["top5_share_pct"] = round((eq_all - eq_wo) / (eq_all - 1) * 100, 1) if eq_all > 1 else None
    res["validated"] = bool(s["n"] >= 30 and s["edge_pct"] > 0 and (s["t"] or 0) >= 2 and pct >= 90)
    return res


def per_year(trades_list):
    """{year: n, avg, win, compounded} from a system result's trade_list (uses each trade's account weight)."""
    out = {}
    for x in trades_list:
        y = x["d"][:4]
        o = out.setdefault(y, {"n": 0, "sum": 0.0, "wins": 0, "eq": 1.0})
        o["n"] += 1
        o["sum"] += x["r"]
        o["wins"] += x["r"] > 0
        o["eq"] *= 1 + x["r"] / 100 * x.get("w", 1 / MAX_POS)
    return [{"year": y, "trades": o["n"], "avg_ret_pct": round(o["sum"] / o["n"], 2),
             "win_rate_pct": round(100 * o["wins"] / o["n"], 1), "account_pct": round((o["eq"] - 1) * 100, 1)}
            for y, o in sorted(out.items())]


def exit_variant(stocks, C, stop_mult, target_mult, max_hold=MAX_HOLD, fee=FEE_PCT_PER_SIDE):
    """Same candidates, different exits (stop = stop_mult x ATR, target = min(target_mult x ATR, 10%)):
    tests whether the result depends on one lucky choice of stop and target."""
    out = defaultdict(list)
    for t, lst in C["cands"].items():
        for cand in lst:
            sc, si, i = cand[:3]
            st = stocks[si]
            c, atr = st["close"][i], st["atr"][i]
            if not (c > 0 and atr > 0) or i + 1 >= len(st["close"]):
                continue
            risk = stop_mult * atr / c * 100
            gain = min(target_mult * atr, 0.10 * c) / c * 100
            r, j = _sim(st["open"], st["high"], st["low"], st["close"], i, risk, gain, max_hold, fee)
            if r is not None:
                out[t].append((sc, si, i, r, j, risk, gain))
    return dict(C, cands=out)


def exit_managed(stocks, C, mode, max_hold=MAX_HOLD, fee=FEE_PCT_PER_SIDE):
    """Same picks, same stop/target, but the stop is managed after entry (see backtest._sim_managed)."""
    out = defaultdict(list)
    for t, lst in C["cands"].items():
        for cand in lst:
            sc, si, i = cand[:3]
            st = stocks[si]
            if i + 1 >= len(st["close"]):
                continue
            r, j = _sim_managed(st["open"], st["high"], st["low"], st["close"], i, st["risk"][i], st["gain"][i],
                                max_hold, fee, mode)
            if r is not None:
                out[t].append((sc, si, i, r, j, st["risk"][i], st["gain"][i]))
    return dict(C, cands=out)


def hold_variant(stocks, C, max_hold, fee=FEE_PCT_PER_SIDE):
    """Same picks, same stop and target, a different time limit (sessions)."""
    out = defaultdict(list)
    for t, lst in C["cands"].items():
        for cand in lst:
            sc, si, i = cand[:3]
            st = stocks[si]
            if i + 1 >= len(st["close"]):
                continue
            r, j = _sim(st["open"], st["high"], st["low"], st["close"], i, st["risk"][i], st["gain"][i], max_hold, fee)
            if r is not None:
                out[t].append((sc, si, i, r, j, st["risk"][i], st["gain"][i]))
    return dict(C, cands=out)


def exit_on_veto(stocks, C, bear, max_hold=MAX_HOLD, fee=FEE_PCT_PER_SIDE):
    """Same picks; also leave at the next open if a bearish veto pattern prints on a close during the trade."""
    out = defaultdict(list)
    for t, lst in C["cands"].items():
        for cand in lst:
            sc, si, i = cand[:3]
            st = stocks[si]
            o, h, l, c = st["open"], st["high"], st["low"], st["close"]
            n = len(c)
            if i + 1 >= n or not o[i + 1] > 0:
                continue
            veto = np.zeros(n, bool)
            for name in bear:
                if name in st["flags"]:
                    veto |= st["flags"][name]
            entry = o[i + 1]
            stop, target = entry * (1 - st["risk"][i] / 100), entry * (1 + st["gain"][i] / 100)
            last = min(i + max_hold, n - 1)
            exit_p, j = c[last], last
            for k in range(i + 1, last + 1):
                if o[k] <= stop:
                    exit_p, j = o[k], k; break
                if l[k] <= stop:
                    exit_p, j = stop, k; break
                if o[k] >= target:
                    exit_p, j = o[k], k; break
                if h[k] >= target:
                    exit_p, j = target, k; break
                if veto[k] and k + 1 < n and k < last:
                    exit_p, j = o[k + 1], k + 1; break
            r = (exit_p - entry) / entry * 100 - 2 * fee
            out[t].append((sc, si, i, r, j, st["risk"][i], st["gain"][i]))
    return dict(C, cands=out)


def per_pattern_exits(stocks, C, sel, split, grid=((1.0, 2.0), (1.0, 3.0), (1.5, 2.5), (1.5, 3.5), (2.0, 3.0), (2.0, 4.0)),
                      max_hold=MAX_HOLD, fee=FEE_PCT_PER_SIDE, cap=4000):
    """Each selected pattern gets its own stop/target (in ATRs), chosen on IN-SAMPLE trades only; a candidate
    uses the setting of its strongest pattern. Returns (variant candidates, {pattern: (stop, target)})."""
    best = {}
    rng = np.random.default_rng(0)
    for name in sel:
        idx_all = []
        for si, st in enumerate(stocks):
            f = st["flags"].get(name)
            if f is None:
                continue
            ii = _dedupe(np.flatnonzero(f & st["valid"] & np.asarray(st["dates"] < split)))
            idx_all += [(si, i) for i in ii]
        if len(idx_all) < 100:
            continue
        if len(idx_all) > cap:
            idx_all = [idx_all[k] for k in rng.choice(len(idx_all), cap, replace=False)]
        scores = []
        for sm, tm in grid:
            rs = []
            for si, i in idx_all:
                st = stocks[si]
                cc, a = st["close"][i], st["atr"][i]
                if not (cc > 0 and a > 0) or i + 1 >= len(cc if hasattr(cc, "__len__") else st["close"]):
                    continue
                risk, gain = sm * a / cc * 100, min(tm * a, 0.10 * cc) / cc * 100
                r, _ = _sim(st["open"], st["high"], st["low"], st["close"], i, risk, gain, max_hold, fee)
                if r is not None:
                    rs.append(r)
            scores.append((np.mean(rs) if rs else -99, (sm, tm)))
        best[name] = max(scores)[1]
    out = defaultdict(list)
    for t, lst in C["cands"].items():
        for cand in lst:
            sc, si, i = cand[:3]
            st = stocks[si]
            fired = [n for n in sel if n in best and st["flags"][n][i]]
            if not fired:
                out[t].append(cand)
                continue
            sm, tm = best[max(fired, key=lambda n: sel[n])]
            cc, a = st["close"][i], st["atr"][i]
            if not (cc > 0 and a > 0) or i + 1 >= len(st["close"]):
                continue
            risk, gain = sm * a / cc * 100, min(tm * a, 0.10 * cc) / cc * 100
            r, j = _sim(st["open"], st["high"], st["low"], st["close"], i, risk, gain, max_hold, fee)
            if r is not None:
                out[t].append((sc, si, i, r, j, risk, gain))
    return dict(C, cands=out), {k: list(v) for k, v in best.items()}


SHRINK_K = 20   # a stock's own record counts like this many average signals: few signals -> close to the average


def stock_track(stocks, sel, start=None, end=None):
    """Each stock's own record with the system's (bullish, selected) patterns: n signals, wins, average trade.
    Signals are de-duplicated like the pattern tests, and only days whose trade result is known count."""
    names = [n for n in sel if any(n in st["flags"] for st in stocks)]
    out = {}
    for st in stocks:
        m = np.zeros(len(st["close"]), bool)
        for n in names:
            if n in st["flags"]:
                m |= np.asarray(st["flags"][n], bool)
        m &= st["valid"]
        if start is not None:
            m &= np.asarray(st["dates"] >= start)
        if end is not None:
            m &= np.asarray(st["dates"] < end)
        idx = _dedupe(np.flatnonzero(m))
        r = st["ret"][idx] if len(idx) else np.array([])
        rr = r - REAL_EXTRA_RT_PCT    # the same trades at Thndr's real cost on 5,000 EGP
        out[st["sym"]] = {"n": int(len(r)), "wins": int((r > 0).sum()), "avg": round(float(r.mean()), 3) if len(r) else None,
                          "wins_real": int((rr > 0).sum()), "avg_real": round(float(rr.mean()), 3) if len(r) else None,
                          "years": round((st["dates"][-1] - st["dates"][0]).days / 365.25, 1)}
    allr = [(v["n"], v["wins"], v["avg"], v["wins_real"], v["avg_real"]) for v in out.values() if v["n"]]
    N = sum(x[0] for x in allr)
    overall = {"n": N, "win_pct": round(100 * sum(x[1] for x in allr) / N, 1) if N else None,
               "avg": round(sum(x[0] * x[2] for x in allr) / N, 3) if N else None,
               "win_real_pct": round(100 * sum(x[3] for x in allr) / N, 1) if N else None,
               "avg_real": round(sum(x[0] * x[4] for x in allr) / N, 3) if N else None}
    return out, overall


def real_track(v, overall):
    """A stock's record and the market-wide one at Thndr's real cost, in the shape shrunk() reads."""
    if v.get("wins_real") is None or overall.get("win_real_pct") is None:
        return None, None
    return ({"n": v.get("n", 0), "wins": v["wins_real"], "avg": v.get("avg_real")},
            {"n": overall["n"], "win_pct": overall["win_real_pct"], "avg": overall["avg_real"]})


def shrunk(v, overall, k=SHRINK_K):
    """Win rate and average trade pulled toward the market-wide figures in proportion to how few signals there are."""
    if not overall.get("n"):
        return None, None
    n = v.get("n", 0)
    win = (v.get("wins", 0) + k * overall["win_pct"] / 100) / (n + k) * 100
    avg = ((v.get("avg") or 0) * n + k * overall["avg"]) / (n + k)
    return round(win, 1), round(avg, 3)


def stock_track_test(stocks, sel, split, min_is=10, min_oos=5):
    """Honesty check: does a stock's record before `split` say anything about its record after it?"""
    tr_is, ov_is = stock_track(stocks, sel, end=split)
    tr_oos, _ = stock_track(stocks, sel, start=split)
    pairs = [(shrunk(tr_is[s], ov_is)[1], tr_oos[s]["avg"]) for s in tr_is
             if tr_is[s]["n"] >= min_is and tr_oos.get(s, {}).get("n", 0) >= min_oos]
    if len(pairs) < 15:
        return {"stocks": len(pairs), "useful": False}
    a = pd.DataFrame(pairs, columns=["is", "oos"])
    corr = float(a["is"].rank().corr(a["oos"].rank()))
    q = a["is"].quantile([1 / 3, 2 / 3]).to_numpy()
    top, bot = a[a["is"] >= q[1]]["oos"].mean(), a[a["is"] <= q[0]]["oos"].mean()
    return {"stocks": len(pairs), "rank_corr": round(corr, 2), "top_third_oos_avg": round(float(top), 3),
            "bottom_third_oos_avg": round(float(bot), 3), "useful": bool(corr > 0.1 and top > bot)}
