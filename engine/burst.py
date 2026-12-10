"""Forward test of the momentum-burst rule (Stockbee's; the best of the variants the research tried): a 4%+ day
closing in the top 30% of its range, on volume above the day before and 1.5x its 20-day average, bought at the
next open (skipped if it opens more than 1.5% higher), stop 1.5 ATR, target min(2.5 ATR, 10%), out after
3 sessions. Paper only: it fills its own shadow book ("burst") so the live record can confirm or kill what the
backtest showed. It never touches the account's trades.
"""
import numpy as np

from .indicators import atr

HOLD = 3
GATE_BREADTH = 35.0   # same market gate as the system (breadth in %)


def candidates(dfs, market, top=4):
    """Today's burst signals, best first. market: the scout's market dict (regime, breadth50)."""
    m = market or {}
    if m.get("regime") == "bear" and (m.get("breadth50") if m.get("breadth50") is not None else 100) < GATE_BREADTH:
        return []
    vals, rows = {}, []
    for s, df in dfs.items():
        if len(df) >= 60:
            vals[s] = float((df["close"] * df["volume"]).tail(20).mean())
    if not vals:
        return []
    cut = np.percentile(list(vals.values()), 30)   # the 70% most traded, like the research
    for s, v in vals.items():
        if not v >= cut:
            continue
        df = dfs[s]
        c, h, lo, vol = (df[k].to_numpy(float) for k in ("close", "high", "low", "volume"))
        if not c[-2] > 0 or c[-1] < 0.1:
            continue
        r = c[-1] / c[-2] - 1
        rng = h[-1] - lo[-1]
        avg = np.nanmean(vol[-20:])   # same as the research: 20-day average including the day itself
        if not (r >= 0.04 and (rng <= 0 or c[-1] >= h[-1] - 0.3 * rng) and vol[-1] > vol[-2] and avg > 0 and vol[-1] >= 1.5 * avg):
            continue
        a = float(atr(df).iloc[-1])
        if not np.isfinite(a) or a <= 0:
            continue
        risk, gain = 1.5 * a / c[-1] * 100, min(2.5 * a, 0.10 * c[-1]) / c[-1] * 100
        if risk > 8:
            continue
        rows.append({"symbol": s, "entry": round(float(c[-1]), 4), "entry_max": round(float(c[-1]) * 1.015, 4),
                     "risk_pct": round(risk, 2), "gain_pct": round(gain, 2), "max_hold": HOLD, "jump_pct": round(r * 100, 2)})
    rows.sort(key=lambda x: -x["jump_pct"])
    return rows[:top]
