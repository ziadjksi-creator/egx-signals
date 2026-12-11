"""The market around a stock (0.87.0): tools that let the team's ideas depend on more than one stock's own chart.

Before this, every idea could only say things like "RSI under 30 and volume twice its average". It could not say
"...while most of the market is above its 50-day average", "...when this stock is in the top tenth of the market by
its 20-day move" or "...when it is stronger than the market this week". Those are the questions a real desk asks.

For every day, from all the stocks the run already has:
- mkt_breadth: share of stocks above their own 50-day average (0-100), the state of the whole market;
- mkt_ret5: the median stock's 5-day change %, how the market moved this week;
- rel5: the stock's 5-day change minus that median, its strength against the market;
- rank_ret20: where the stock's 20-day change ranks among all stocks that day (0 = weakest, 100 = strongest);
- rank_vol: where today's volume (against its own 20-day average) ranks among all stocks that day.

Everything for a day uses closes up to and including that day, never after (a test truncates the future and checks
nothing changes). A day with fewer than MIN_STOCKS stocks has no value (NaN), and so does a stock the context was not
built with: an idea that needs a context feature then simply finds no cases. Nothing here touches the trading rules.
"""
import numpy as np
import pandas as pd

MIN_STOCKS, MIN_LEN = 10, 60
FEATURES = {"mkt_breadth": "% الأسهم فوق متوسط 50 يوم (حالة السوق كله)", "mkt_ret5": "تغير السوق 5 أيام % (السهم الوسط)",
            "rel5": "قوة السهم قدام السوق 5 أيام %", "rank_ret20": "ترتيب السهم بين كل الأسهم بتغير 20 يوم (0-100)",
            "rank_vol": "ترتيب السهم بين كل الأسهم بسيولة النهارده (0-100)"}
_STATE = {"id": None, "by_key": {}}


def _key(d):
    from .shadia import content_key   # late import: shadia reads shady_mind, which reads this module
    return content_key(d)


def _own(d):
    c, v = d["close"].astype(float), d["volume"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"up50": (c > c.rolling(50, min_periods=50).mean()).where(c.rolling(50, min_periods=50).mean().notna()),
                "ret5": (c / c.shift(5) - 1) * 100, "ret20": (c / c.shift(20) - 1) * 100,
                "volr": v / v.rolling(20, min_periods=20).mean()}


def build(dfs):
    """Every stock's context features, aligned to its own days. Returns {content_key: {feature: array}}."""
    stocks = {s: d for s, d in dfs.items() if len(d) >= MIN_LEN}
    if len(stocks) < MIN_STOCKS:
        return {}
    own = {s: _own(d) for s, d in stocks.items()}
    P = {k: pd.DataFrame({s: own[s][k] for s in stocks}).sort_index() for k in ("up50", "ret5", "ret20", "volr")}
    count = P["ret5"].notna().sum(axis=1)
    enough = count >= MIN_STOCKS
    breadth = (P["up50"].astype(float).mean(axis=1) * 100).where(P["up50"].notna().sum(axis=1) >= MIN_STOCKS)
    mret5 = P["ret5"].median(axis=1).where(enough)
    rel5 = P["ret5"].sub(mret5, axis=0)
    r20 = P["ret20"].rank(axis=1, pct=True).mul(100).where(P["ret20"].notna().sum(axis=1) >= MIN_STOCKS, axis=0)
    rv = P["volr"].rank(axis=1, pct=True).mul(100).where(P["volr"].notna().sum(axis=1) >= MIN_STOCKS, axis=0)
    out = {}
    for s, d in stocks.items():
        ix = d.index
        out[_key(d)] = {"mkt_breadth": breadth.reindex(ix).to_numpy(float), "mkt_ret5": mret5.reindex(ix).to_numpy(float),
                        "rel5": rel5[s].reindex(ix).to_numpy(float), "rank_ret20": r20[s].reindex(ix).to_numpy(float),
                        "rank_vol": rv[s].reindex(ix).to_numpy(float)}
    return out


def use(dfs):
    """Build the context for this run's prices (once per set of prices) and make every feature read include it."""
    ident = hash(tuple(sorted((s, _key(d)) for s, d in dfs.items() if len(d) >= MIN_LEN)))
    if ident != _STATE["id"]:
        _STATE["by_key"] = build(dfs)
        _STATE["id"] = ident if _STATE["by_key"] else None
    return bool(_STATE["by_key"])


def clear():
    _STATE["id"], _STATE["by_key"] = None, {}


def ident():
    return _STATE["id"]


def for_frame(d):
    """The context features of one stock's table, or NaN arrays when it is not in the current context."""
    got = _STATE["by_key"].get(_key(d)) if _STATE["by_key"] else None
    if got:
        return got
    nan = np.full(len(d), np.nan)
    return {f: nan for f in FEATURES}
