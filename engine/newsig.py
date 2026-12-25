"""New-information signals, tested as one pre-registered batch (written down before the first run, 2026-12-11).

The system already has 93 price patterns; another one like them mostly adds a trial, not information. These
two carry something the 93 don't look at:

- drop_rebound: EGX research (Boubaker, Farag & Nguyen 2015; Farag 2015) found overreaction: big losers bounce
  within 1-3 days, especially near the daily price limits. Event: the stock fell >= 7% today and closed in the
  bottom quarter of its range. Buy at the next session's average price, sell at the close 3 sessions later.
- sector_lag: the stock fell >= 7% more than its sector's median over 5 sessions (the sector didn't fall, the
  stock did). Buy at the next session's average price, sell at the close 5 sessions later.

Each signal day is judged against the average of every liquid stock over the very same sessions (the control),
so a rising market can't make a signal look good. Rules are fixed here and not tuned; the research only reports.
A signal is "passed" only if its out-of-sample excess clears the multiple-testing bar for all trials counted,
it was positive in-sample too, and it still earns after round-trip costs. Passing never switches anything on:
it only makes the signal a candidate for the shadow book.
"""
import math

import numpy as np
import pandas as pd

from . import knowledge

RULES = {
    "drop_rebound": {"hold": 3, "drop": -0.07, "close_pos": 0.25,
                     "ar": "ارتداد بعد نزول كبير (7% أو أكتر وقفل قريب من أقل سعر)"},
    "sector_lag": {"hold": 5, "lag": -0.07, "min_sector": 3,
                   "ar": "سهم وقع أكتر من قطاعه بـ 7% في 5 جلسات"},
}
ROUND_TRIP_PCT = 1.2   # Thndr fees both ways plus a little slippage, on a small account


def _wide(stocks, key):
    return pd.DataFrame({s["sym"]: pd.Series(s[key], index=s["dates"]) for s in stocks}).sort_index()


def _bad(stocks, index, hold):
    """Days near an unadjusted corporate action or bad tick: no signal may use them."""
    out = pd.DataFrame(False, index=index, columns=[s["sym"] for s in stocks])
    for s in stocks:
        j = np.flatnonzero(knowledge.jump_mask(s["open"], s["close"]))
        if not len(j):
            continue
        pos = index.get_indexer(s["dates"][j])
        col = out[s["sym"]].to_numpy().copy()
        for k in pos[pos >= 0]:
            col[max(0, k - hold - 6):k + 60] = True
        out[s["sym"]] = col
    return out


def _tstat(x, hold):
    x = pd.Series(x).dropna()
    n = len(x)
    if n < 10 or x.std(ddof=1) == 0:
        return None
    # signal days overlap (each holds `hold` sessions): count about n / hold independent observations
    return round(float(x.mean() / (x.std(ddof=1) / math.sqrt(max(n / hold, 1)))), 2)


def _judge(excess, net, split, hold):
    out = {}
    for part, m in (("is", excess.index < split), ("oos", excess.index >= split)):
        e, r = excess[m].dropna(), net[m].dropna()
        out[part] = {"days": int(len(e)), "events": None, "avg_excess_pct": round(float(e.mean() * 100), 3) if len(e) else None,
                     "avg_net_pct": round(float(r.mean() * 100), 3) if len(r) else None,
                     "beat_pct": round(float((e > 0).mean() * 100), 1) if len(e) else None, "t": _tstat(e, hold)}
    return out


def evaluate(stocks, mkt, sector_of, split, t_bar):
    """Event study of every rule in RULES. Returns {name: {...is/oos stats..., passed, label_ar}}."""
    C, O, H, L = (_wide(stocks, k) for k in ("close", "open", "high", "low"))
    # 2.69.1: the feed's "open" is yesterday's close on most days, a price nobody can still get: a stock that fell 7%
    # and bounced was "bought" before the bounce. The next session's average is what a buyer really pays.
    A = (H + L + C) / 3
    liq = mkt["liq"].reindex(index=C.index, columns=C.columns)
    res = {}
    for name, R in RULES.items():
        h = R["hold"]
        fwd = C.shift(-h) / A.shift(-1) - 1   # buy at the next session's average price, sell at the close h sessions later
        ok = (liq >= knowledge.LIQ_PCT) & (C >= knowledge.MIN_PRICE) & ~_bad(stocks, C.index, h) & fwd.notna()
        ok &= O.shift(-1) <= C * 1.10   # the next day must open where a buyer can still get in
        ctl = fwd.where(ok).mean(axis=1)
        if name == "drop_rebound":
            r1 = C / C.shift(1) - 1
            rng = (H - L).where(H > L)
            sig = (r1 <= R["drop"]) & ((C - L) / rng <= R["close_pos"])
        else:
            s5 = C / C.shift(5) - 1
            secs = pd.Series({c: sector_of.get(c) for c in C.columns}).dropna()
            diff = pd.DataFrame(np.nan, index=C.index, columns=C.columns)
            for sec, cols in secs.groupby(secs).groups.items():
                cols = list(cols)
                if len(cols) < R["min_sector"]:
                    continue
                sub = s5[cols].where(ok[cols])
                cnt = sub.notna().sum(axis=1)
                med = sub.median(axis=1).where(cnt >= R["min_sector"])
                diff[cols] = sub.sub(med, axis=0)
            sig = diff <= R["lag"]
        sig = sig & ok
        got = fwd.where(sig)
        n_ev = int(sig.to_numpy().sum())
        day = got.mean(axis=1)
        excess = (day - ctl).where(day.notna())
        net = day - ROUND_TRIP_PCT / 100
        J = _judge(excess, net, split, h)
        J["is"]["events"] = int(sig[sig.index < split].to_numpy().sum())
        J["oos"]["events"] = int(sig[sig.index >= split].to_numpy().sum())
        o_ = J["oos"]
        passed = bool(o_["t"] is not None and o_["t"] >= t_bar and (J["is"]["avg_excess_pct"] or 0) > 0
                      and (o_["avg_net_pct"] or 0) > 0 and o_["days"] >= 30)
        res[name] = {"label_ar": R["ar"], "hold": h, "events": n_ev, **J, "t_bar": t_bar, "passed": passed}
    return res
