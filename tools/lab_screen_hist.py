"""2.45 study: what did stocks that met each screening condition do next, historically?

For every session 2016-2026 and every stock, each condition of the page's screener that can be rebuilt from daily prices
is checked at that close (same thresholds as the page). Then the stocks that met it are followed for the next 5 and 20
sessions, against the average stock that same day (equal weight, all stocks with data). Days are sampled every 5th / 20th
session so the periods do not overlap. Reported per condition: the average margin over the average stock, how often a
period beat it, the number of stocks a day, and the margin year by year. Before costs. This is a description of the past
for the screener page; it does not change any forecast or rule."""
import json

import numpy as np
import pandas as pd

from lab_common import frames, save
from engine import indicators, nextday

fr, notes = frames(fresh=False)
C = nextday._panel(fr, "close")
H = nextday._panel(fr, "high").reindex(C.index)
Lo = nextday._panel(fr, "low").reindex(C.index)
V = nextday._panel(fr, "volume").reindex(C.index)
C = C[C.index >= "2015-01-01"]
H, Lo, V = H.reindex(C.index), Lo.reindex(C.index), V.reindex(C.index)
r1 = (C / C.shift(1) - 1).clip(-0.25, 0.25)
mkt = r1.mean(axis=1)
val = C * V
RSI = pd.DataFrame({s: indicators.rsi(C[s].dropna()) for s in C.columns}).reindex(C.index)
TR = pd.concat([(H - Lo), (H - C.shift(1)).abs(), (Lo - C.shift(1)).abs()]).groupby(level=0).max()
ATR = TR.reindex(C.index).rolling(14, min_periods=10).mean()
mk60 = (1 + mkt).rolling(60, min_periods=40).apply(np.prod, raw=True) - 1
cond = {
    "rs": (C / C.shift(60) - 1).sub(mk60, axis=0) > 0,
    "hi": C >= 0.95 * H.rolling(250, min_periods=200).max(),
    "lo": C <= 1.08 * Lo.rolling(250, min_periods=200).min(),
    "os": RSI < 30,
    "ob": RSI > 70,
    "calm": (ATR / C) < 0.03,
    "liq": val.rolling(20, min_periods=10).mean() >= 5e6,
    "vol": val / val.shift(1).rolling(20, min_periods=10).mean() >= 2,
    # 2.51: the opportunity scanner's three price patterns, built from closes exactly as the page builds them
    "brk": (C >= C.rolling(20, min_periods=20).max()) & (C > C.shift(1)),
    "pull": (C > C.rolling(50, min_periods=50).mean()) & (C.rolling(20, min_periods=20).mean() > C.rolling(50, min_periods=50).mean())
            & ((C / C.rolling(20, min_periods=20).mean() - 1).abs() <= 0.02),
    "turn": (C.rolling(20, min_periods=20).mean() > C.rolling(50, min_periods=50).mean())
            & (C.rolling(20, min_periods=20).mean().shift(5) <= C.rolling(50, min_periods=50).mean().shift(5)),
}
ok = C.notna() & val.rolling(20, min_periods=10).mean().gt(0)
out = {"notes": notes, "from": str(C.index[0].date()), "to": str(C.index[-1].date()), "conds": {}}
for h in (5, 20):
    fwd = C.shift(-h) / C - 1
    fwd = fwd.where(ok)
    avg = fwd.mean(axis=1)
    exc = fwd.sub(avg, axis=0)
    days = C.index[:-h][::h]
    for k, m in cond.items():
        m = m.fillna(False) & ok
        e = exc.loc[days].where(m.loc[days])
        per_day = e.mean(axis=1)
        n = m.loc[days].sum(axis=1)
        per_day = per_day[n >= 3].dropna() * 100
        yrs = {str(y): round(float(per_day[per_day.index.year == y].mean()), 2) for y in sorted(set(per_day.index.year))}
        r = out["conds"].setdefault(k, {})
        if per_day.empty:
            r[f"h{h}"] = None
            continue
        r[f"h{h}"] = {"margin_pct": round(float(per_day.mean()), 2), "beat_share": round(float((per_day > 0).mean()), 3),
                      "periods": int(len(per_day)), "stocks_a_day": round(float(n[n >= 3].mean()), 1) if (n >= 3).any() else 0,
                      "years": yrs, "pos_years": sum(1 for v in yrs.values() if v > 0), "n_years": len(yrs)}
        print(k, h, json.dumps(r[f"h{h}"]), flush=True)
save("screen_hist.json", out)

