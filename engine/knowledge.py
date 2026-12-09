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
from .backtest import _sim
from .features import NAMES, BULLISH, BEARISH, compute
from .strategy import FEE_PCT_PER_SIDE, regime_series

MAX_HOLD = 10
DEDUPE = 5        # same pattern on the same stock within 5 bars counts once
MIN_PRICE = 0.1   # EGP
LIQ_PCT = 0.3     # keep the 70% most traded stocks each day
MAX_POS = 2
GATE_BREADTH = 0.35
MAX_GAP = 0.015    # executive rule: skip the trade if it opens more than 1.5% above the signal close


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
    for k in ("open", "high", "low", "close", "atr"):
        st[k] = d[k].to_numpy(float)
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
    return {"liq": liq, "ew": ew, "regime": regime, "breadth": breadth}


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


def build_kb(stocks, mkt, fee=FEE_PCT_PER_SIDE):
    for st in stocks:
        day_returns(st, mkt["liq"][st["sym"]], fee)
    all_ret = pd.concat([pd.Series(st["ret"][st["valid"]], index=st["dates"][st["valid"]]) for st in stocks])
    base = all_ret.groupby(level=0).mean()
    dates = base.index.sort_values()
    split = dates[int(len(dates) * 0.7)]
    period_base = {"is": all_ret[all_ret.index < split], "oos": all_ret[all_ret.index >= split]}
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
    patterns.sort(key=lambda p: (p["validated"], p["direction"] > 0, (p["oos"].get("edge_pct") or -99)), reverse=True)
    return {"split_date": str(split.date()), "period": {"start": str(dates[0].date()), "end": str(dates[-1].date())},
            "baseline": {k: {"n": int(len(v)), "avg_ret_pct": round(float(v.mean()), 3) if len(v) else None,
                             "win_rate_pct": round(float((v > 0).mean() * 100), 1) if len(v) else None}
                         for k, v in period_base.items()},
            "patterns": patterns, "_base": base, "_split": split}


def system_backtest(stocks, mkt, kb, fee=FEE_PCT_PER_SIDE, max_pos=MAX_POS, n_random=300, seed=7, gap_rule=True):
    """Run Scout -> Analyst -> Executive on the OOS period using ONLY in-sample knowledge.
    gap_rule: apply the live entry rule (no entry if the open is >1.5% above the signal close) to the system
    AND to the random benchmark, so both face the same fills."""
    base, split = kb["_base"], kb["_split"]
    sel = {p["name"]: p["is"]["edge_pct"] for p in kb["patterns"] if p["direction"] > 0 and p["is_selected"]}
    bear = [p["name"] for p in kb["patterns"] if p["direction"] < 0 and p["is_selected"]]
    cands = defaultdict(list)
    pool = defaultdict(list)
    for si, st in enumerate(stocks):
        n = len(st["close"])
        oos = np.asarray(st["dates"] >= split)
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
        for i in np.flatnonzero(ok):
            cands[st["dates"][i]].append((score[i] + 0.1 * (cnt[i] - 1), si, i))
    busy, held = [None] * max_pos, [None] * max_pos
    slot_eq = [1.0] * max_pos
    trades = []
    for t in sorted(cands):
        reg, br = mkt["regime"].get(t, "unknown"), mkt["breadth"].get(t, np.nan)
        if reg == "bear" and br < GATE_BREADTH:
            continue  # executive: no new longs in a falling, narrow market
        free = [k for k in range(max_pos) if busy[k] is None or busy[k] <= t]
        for sc, si, i in sorted(cands[t], reverse=True):
            if not free:
                break
            st = stocks[si]
            if any(held[k] == st["sym"] and busy[k] is not None and busy[k] > t for k in range(max_pos)):
                continue
            k = free.pop(0)
            r, j = st["ret"][i], st["jx"][i]
            busy[k], held[k] = st["dates"][j], st["sym"]
            slot_eq[k] *= 1 + r / 100
            trades.append({"date": t, "exit": st["dates"][j], "symbol": st["sym"], "ret": float(r),
                           "price": float(st["close"][i]),
                           "excess": float(r - base.get(t, np.nan)), "slot": k, "regime": reg})
    res = {"max_positions": max_pos, "selected_patterns": len(sel), "veto_patterns": len(bear),
           "oos_start": str(split.date()), "entry_rule": "skip if open > close +1.5%" if gap_rule else "always enter at open"}
    if not trades:
        res.update({"trades": 0, "validated": False})
        return res
    rets = np.array([x["ret"] for x in trades])
    ex = np.array([x["excess"] for x in trades])
    dts = pd.DatetimeIndex([x["date"] for x in trades])
    s = _stats(rets, ex, dts)
    # equity curve on exit order
    eq, curve = [1.0] * max_pos, []
    for x in sorted(trades, key=lambda x: x["exit"]):
        eq[x["slot"]] *= 1 + x["ret"] / 100
        curve.append(sum(eq) / max_pos)
    curve = np.array(curve)
    dd = float((curve / np.maximum.accumulate(curve) - 1).min() * 100)
    total = (sum(slot_eq) / max_pos - 1) * 100
    end = mkt["ew"].index[-1]
    years = max((end - split).days / 365.25, 1e-9)
    ew = mkt["ew"]
    bh = (ew.iloc[-1] / ew.loc[ew.index >= split].iloc[0] - 1) * 100
    rng = np.random.default_rng(seed)
    rand_means = []
    for _ in range(n_random):
        rand_means.append(np.mean([rng.choice(pool[t]) for t in dts if pool[t]]))
    pct = float((np.array(rand_means) < rets.mean()).mean() * 100)
    res.update({"trades": s["n"], "win_rate_pct": s["win_rate_pct"], "avg_ret_pct": s["avg_ret_pct"],
                "edge_pct": s["edge_pct"], "t": s["t"], "total_return_pct": round(total, 1),
                "cagr_pct": round(((1 + total / 100) ** (1 / years) - 1) * 100, 1), "max_drawdown_pct": round(dd, 1),
                "index_buy_hold_pct": round(float(bh), 1), "random_avg_ret_pct": round(float(np.mean(rand_means)), 3),
                "beats_random_pct": round(pct, 1),
                "trades_per_month": round(s["n"] / max((end - split).days / 30.44, 1e-9), 2),
                "trade_list": [{"d": str(x["date"].date()), "r": round(x["ret"], 3), "p": round(x["price"], 3)}
                               for x in trades],
                "recent_trades": [{"date": str(x["date"].date()), "symbol": x["symbol"], "ret": round(x["ret"], 2)}
                                  for x in trades[-15:]]})
    res["validated"] = bool(s["n"] >= 30 and s["edge_pct"] > 0 and (s["t"] or 0) >= 2 and pct >= 90)
    return res
