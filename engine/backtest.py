"""Walk-forward backtest of the live rules. Signal at the close of day i, entry at the open of day i+1.

Besides the strategy's own trades it measures a baseline: entering EVERY day with the same exit rules.
The strategy is only worth using if its average trade beats that baseline (the "edge").
"""
import math
import pandas as pd
from .strategy import signals_all_days, FEE_PCT_PER_SIDE, MIN_BARS


def passes(s, min_score=60, min_rr=1.5, min_net=0.5):
    return s is not None and s.score >= min_score and s.rr >= min_rr and s.net_gain_pct >= min_net


def _arrays(df):
    return tuple(df[k].to_numpy(dtype=float) for k in ("open", "high", "low", "close"))


def _sim(o, h, l, c, i, risk_pct, gain_pct, max_hold, fee):
    """Enter at o[i+1]. Exit at the stop or target (a gap through either fills at that day's open),
    otherwise at the close after max_hold days. Stop is checked first when both are touched (conservative)."""
    n = len(o)
    entry = o[i + 1]
    if not entry > 0:
        return None, i + 1
    stop, target = entry * (1 - risk_pct / 100), entry * (1 + gain_pct / 100)
    last = min(i + max_hold, n - 1)
    exit_p, j = c[last], last
    for k in range(i + 1, last + 1):
        if o[k] <= stop:
            exit_p, j = o[k], k
            break
        if l[k] <= stop:
            exit_p, j = stop, k
            break
        if o[k] >= target:
            exit_p, j = o[k], k
            break
        if h[k] >= target:
            exit_p, j = target, k
            break
    return (exit_p - entry) / entry * 100 - 2 * fee, j


def simulate(df, i, sig, max_hold=10, fee=FEE_PCT_PER_SIDE):
    o, h, l, c = _arrays(df)
    return _sim(o, h, l, c, i, sig.risk_pct, sig.gain_pct, max_hold, fee)


def backtest_symbol(symbol, df, index_df=None, min_score=60, min_rr=1.5, min_net=0.5, max_hold=10,
                    fee=FEE_PCT_PER_SIDE):
    """Returns (strategy_trades, baseline_returns)."""
    o, h, l, c = _arrays(df)
    n = len(df)
    trades, base, free_from = [], [], 0
    for i, s in signals_all_days(symbol, df, index_df, fee):
        if s is None or i > n - 2:
            continue
        ret, j = _sim(o, h, l, c, i, s.risk_pct, s.gain_pct, max_hold, fee)
        if ret is None:
            continue
        base.append(ret)
        if i >= free_from and passes(s, min_score, min_rr, min_net):
            trades.append({"symbol": symbol, "date": str(df.index[i].date()), "score": round(s.score, 1),
                           "regime": s.regime, "ret": round(float(ret), 3), "days": int(j - i)})
            free_from = j  # one position per stock at a time
    return trades, base


def stats(rets):
    if not rets:
        return {"n": 0}
    r = pd.Series(rets, dtype=float)
    w, ls = r[r > 0], r[r <= 0]
    loss_sum = float(-ls.sum())
    return {
        "n": int(len(r)),
        "win_rate_pct": round(float((r > 0).mean() * 100), 1),
        "avg_ret_pct": round(float(r.mean()), 3),
        "median_ret_pct": round(float(r.median()), 3),
        "avg_win_pct": round(float(w.mean()), 3) if len(w) else None,
        "avg_loss_pct": round(float(ls.mean()), 3) if len(ls) else None,
        "profit_factor": round(float(w.sum()) / loss_sum, 2) if loss_sum > 0 else None,
    }


def run_universe(dfs, index_df=None, **kw):
    trades, base, per = [], [], {}
    start = end = None
    for sym, df in dfs.items():
        t, b = backtest_symbol(sym, df, index_df, **kw)
        trades += t
        base += b
        if t:
            per[sym] = stats([x["ret"] for x in t])
        if len(df) > MIN_BARS:
            s0, e0 = df.index[MIN_BARS], df.index[-1]
            start = s0 if start is None or s0 < start else start
            end = e0 if end is None or e0 > end else end
    rets = [x["ret"] for x in trades]
    S, B = stats(rets), stats(base)
    edge = edge_t = None
    if S["n"] and B["n"]:
        edge = round(S["avg_ret_pct"] - B["avg_ret_pct"], 3)
        if S["n"] > 1:
            sd = float(pd.Series(rets).std(ddof=1))
            edge_t = round(edge / (sd / math.sqrt(S["n"])), 2) if sd > 0 else None
    if trades:
        S["avg_days"] = round(sum(x["days"] for x in trades) / len(trades), 1)
    by_regime = {}
    for reg in sorted({x["regime"] for x in trades}):
        by_regime[reg] = stats([x["ret"] for x in trades if x["regime"] == reg])
    trades.sort(key=lambda x: x["date"])
    return {
        "period": {"start": str(start.date()) if start is not None else None,
                   "end": str(end.date()) if end is not None else None},
        "strategy": S,
        "baseline_every_day": B,
        "edge_pct_per_trade": edge,
        "edge_t": edge_t,
        "by_regime": by_regime,
        "per_symbol": dict(sorted(per.items(), key=lambda kv: -kv[1]["avg_ret_pct"])),
        "recent_trades": trades[-20:],
    }


def _sim_managed(o, h, l, c, i, risk_pct, gain_pct, max_hold, fee, mode):
    """Like _sim, with the stop managed after entry (decided on each day's close, applied from the next day):
    mode 'be'    = once a close is 1R above entry, the stop moves to entry (a winner can't turn into a loss)
    mode 'trail' = the stop follows the highest close at the original distance (locks in part of a run)."""
    n = len(o)
    entry = o[i + 1]
    if not entry > 0:
        return None, i + 1
    stop, target = entry * (1 - risk_pct / 100), entry * (1 + gain_pct / 100)
    dist = entry - stop
    last = min(i + max_hold, n - 1)
    exit_p, j, top = c[last], last, entry
    for k in range(i + 1, last + 1):
        if o[k] <= stop:
            exit_p, j = o[k], k
            break
        if l[k] <= stop:
            exit_p, j = stop, k
            break
        if o[k] >= target:
            exit_p, j = o[k], k
            break
        if h[k] >= target:
            exit_p, j = target, k
            break
        top = max(top, c[k])
        if mode == "be" and c[k] >= entry + dist:
            stop = max(stop, entry)
        elif mode == "trail":
            stop = max(stop, top - dist)
    return (exit_p - entry) / entry * 100 - 2 * fee, j
