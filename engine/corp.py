"""Repair the price jumps a corporate action leaves in an unadjusted feed.

Yahoo serves EGX already adjusted, but it carries no data at all for about thirty listed stocks. Those come
from TradingView's chart feed, which adjusts for splits and not for bonus shares or capital increases, so the
price halves overnight and the backtest reads a -50% day. Nine stocks are dropped for this.

A real corporate action looks like one overnight gap with no gap inside the day that caused it: the close is
far from the next open, while that day's own open-to-close move is ordinary. A crash looks different - the
day itself moves. Only gaps that pass that test, and whose ratio is close to a simple fraction, are repaired,
by scaling every bar before the gap. Everything else is left alone and the stock stays excluded.

What makes this safe is not the fraction test - with denominators up to ten, most ratios sit near some
fraction. It is the three conditions together: the gap is bigger than a trading day on EGX can produce
(the exchange caps a day at 20%), the day that opened the gap traded normally, and the new price level
holds for a week afterwards. A crash fails the first, a bad print fails the third.

Safety is measured, not assumed: running this over a feed that is already adjusted must find nothing.
"""
import numpy as np

from .knowledge import JUMP_DOWN, JUMP_UP

RATIOS = [(a, b) for b in range(2, 11) for a in range(1, b)] + [(b, a) for b in range(2, 6) for a in range(1, b)]
TOL = 0.06          # the gap must land within 6% of a simple fraction (the day's own move is in there too)
MAX_INTRADAY = 0.08  # the day that caused the gap must itself be an ordinary day
LEVEL = 5            # days either side used to check the new price level holds
LEVEL_TOL = 0.15


def find(df):
    """Gaps that look like a corporate action: [{i, date, ratio, gap_pct}] with i the first bar AFTER it."""
    o, c = df["open"].to_numpy(float), df["close"].to_numpy(float)
    out = []
    for i in range(1, len(df)):
        if not (c[i - 1] > 0 and o[i] > 0):
            continue
        g = o[i] / c[i - 1]
        if JUMP_DOWN <= g <= JUMP_UP:
            continue   # inside what trading can do: EGX caps a day at 20%, so this is a price move, not an action
        if abs(c[i] / o[i] - 1) > MAX_INTRADAY:
            continue                                   # the day itself crashed or soared: not an action
        best = min(RATIOS, key=lambda r: abs(g - r[0] / r[1]))
        if abs(g - best[0] / best[1]) / g > TOL:
            continue                                   # not a clean fraction: leave it alone
        # the new level has to STAY: a corporate action moves the price for good, while one bad bar snaps
        # back the next day and would corrupt every bar before it if we scaled on it
        a, b = c[max(0, i - LEVEL):i], c[i:i + LEVEL]
        if len(a) < 3 or len(b) < 3:
            continue
        if abs(float(np.median(b)) / float(np.median(a)) / g - 1) > LEVEL_TOL:
            continue
        out.append({"i": i, "date": str(df.index[i].date()), "ratio": best[0] / best[1],
                    "as_fraction": f"{best[0]}/{best[1]}", "gap_pct": round((g - 1) * 100, 2)})
    return out


def adjust(df):
    """Scale every bar before each detected action, so the series is continuous. Returns (df, actions)."""
    acts = find(df)
    if not acts:
        return df, []
    f = np.ones(len(df))
    for a in acts:
        f[: a["i"]] *= a["ratio"]
    out = df.copy()
    for col in ("open", "high", "low", "close"):
        if col in out:
            out[col] = out[col].to_numpy(float) * f
    if "volume" in out:                                 # shares outstanding moved the other way
        out["volume"] = out["volume"].to_numpy(float) / f
    return out, acts
