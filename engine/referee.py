"""الحكم الواحد (2.70.0): one honest measure of a rule, shared by the whole team.

Up to 2.69.1 every member measured an idea his own way, and all the ways shared the same three mistakes:
* the trade was bought at the close of the very day that gave the signal, a price that is gone once the signal exists;
* the result was compared with the average of every day of every year, so "buy when most stocks are rising" won just by
  living in the good years;
* every stock on every day counted as a separate proof, although a five-day hold shares four days with the next one
  and the stocks of one day move together.
The result: 55 of 56 ideas "passed", with a median t of 10.6 and +1.19% a trade, and their 23 paper trades then lost
0.51% on average. Measured the way below, the same ideas have a median t of 1.6 and +0.2%, and none of the 60 beats
its own costs in both parts of history.

What is measured here:
* price   - bought at the next session's average price (high + low + close) / 3, sold at the average price h sessions later;
* rows    - only a stock that trades enough (median value of 20 sessions), that traded the next day, and that was not
            stuck at its upper limit all day (nobody can buy it there);
* edge    - the trade's return minus the average of every tradeable stock over the SAME sessions;
* cost    - Thndr's fees on a 5,000 EGP order plus a slippage that grows as the stock trades less;
* t       - every signal day counts once, days are put in blocks of 2h sessions, and only the blocks are counted;
* history - split once at SEAL. Everything is looked for before it; what is after it is opened for a finished idea only,
            and among all the ideas ever opened there the bar follows Benjamini-Hochberg (FDR), so at most about
            FDR of the accepted ones are luck.
Nothing here changes a trading rule, a price or money.
"""
import math

import numpy as np
import pandas as pd

from . import costs

SEAL = "2024-01-01"            # the team looks for ideas before this day; the days after it are opened once per idea
EMBARGO = 15                   # sessions left out before the seal, so a hold that starts before it does not end after it
MIN_VALUE = 1_000_000.0        # EGP a day (median of 20 sessions) for a stock to count
MIN_STOCKS, MIN_LEN = 10, 60
LOCK_UP = 0.04                 # a session with one price only, this far above the last close: no seller at the limit
CLIP = (-0.5, 1.0)
TIERS = ((20e6, 0.10), (5e6, 0.25), (0.0, 0.50))      # (value a day, slippage % on each side)
MIN_BLOCKS = 8
FDR = 0.20
SEAL_T = 1.65                  # the least a sealed t can be, whatever the count of ideas opened

_STATE = {"id": None, "by": {}}


def _key(d):
    from .shadia import content_key      # late import: shadia reads this module
    return content_key(d)


def cost_pct(value):
    """Round trip in % for a stock that trades `value` EGP a day: Thndr's fees on 5,000 EGP plus slippage both ways."""
    fee = costs.round_trip_pct(costs.REF_POSITION_EGP)
    v = np.asarray(value, float)
    slip = np.full(v.shape, TIERS[-1][1])
    for lim, s in reversed(TIERS[:-1]):
        slip = np.where(v >= lim, s, slip)
    return fee + 2 * slip


def _own(d):
    c = d["close"].astype(float)
    h = d["high"].astype(float) if "high" in d else c
    lo = d["low"].astype(float) if "low" in d else c
    v = d["volume"].astype(float) if "volume" in d else pd.Series(np.nan, index=d.index)
    val = (c * v).rolling(20, min_periods=20).median()
    a = (np.fmax(h, c) + np.fmin(lo, c) + c) / 3
    stuck = (h <= lo * 1.0005) & (c / c.shift(1) - 1 > LOCK_UP)
    can = (v.shift(-1) > 0) & ~stuck.shift(-1, fill_value=False)
    return a.to_numpy(float), val.to_numpy(float), can.to_numpy(bool)


class Book:
    """The market once: every stock's tradeable rows, and each hold's return against the same sessions' average."""

    def __init__(self, dfs):
        self.d = {}
        for s, d in dfs.items():
            if len(d) >= MIN_LEN and not str(s).startswith("^") and isinstance(d.index, pd.DatetimeIndex):
                self.d[_key(d)] = (s, d.index, *_own(d))
        self.ex, self.raw = {}, {}
        vals = pd.DataFrame({k: pd.Series(x[3], index=x[1]) for k, x in self.d.items()}) if self.d else pd.DataFrame()
        # on a day when half the market trades less than MIN_VALUE (or in a made-up test market) the median is the line
        self.line = np.minimum(MIN_VALUE, vals.median(axis=1)) if len(vals) else pd.Series(dtype=float)
        self.days = vals.index.values.astype("datetime64[D]").astype(np.int64) if len(vals) else np.array([], np.int64)
        self.ok = {}
        for k, x in self.d.items():
            line = self.line.reindex(x[1]).to_numpy(float)
            with np.errstate(invalid="ignore"):
                self.ok[k] = (x[3] >= line) & x[4]

    def _build(self, h):
        raw = {}
        for k, x in self.d.items():
            a = x[2]
            r = np.full(len(a), np.nan)
            if len(a) > h + 1:
                r[:-(h + 1)] = np.clip(a[h + 1:] / a[1:-h] - 1, *CLIP)
            raw[k] = np.where(self.ok[k], r, np.nan)
        P = pd.DataFrame({k: pd.Series(v, index=self.d[k][1]) for k, v in raw.items()})
        n = P.notna().sum(axis=1)
        mk = P.mean(axis=1).where(n >= MIN_STOCKS)
        if not mk.notna().any():         # a handful of stocks has no market to compare with
            mk = pd.Series(0.0, index=P.index)
        self.raw[h] = raw
        self.ex[h] = {k: raw[k] - mk.reindex(self.d[k][1]).to_numpy(float) for k in raw}

    def rows(self, k, h):
        if h not in self.ex:
            self._build(h)
        return self.ex[h].get(k), self.raw[h].get(k)


def use(dfs):
    """Measure this run's market once. Every member then reads the same numbers."""
    ident = hash(tuple(sorted((s, _key(d)) for s, d in (dfs or {}).items() if len(d) >= MIN_LEN)))
    if ident != _STATE["id"]:
        _STATE["book"] = Book(dfs or {})
        _STATE["id"] = ident
    return _STATE["book"]


def clear():
    _STATE.update(id=None, book=None)


def _book(d, k):
    b = _STATE.get("book")
    if b is None or k not in b.d:        # a table from outside the run: measured alone, with no market beside it
        b = Book({"x": d})
    return b


def ret(d, h):
    """For each day of a stock: what a buyer after that day's signal earned over h sessions, minus the market (fractions)."""
    k = _key(d)
    ex, _ = _book(d, k).rows(k, int(h))
    return ex if ex is not None else np.full(len(d), np.nan)


def raw(d, h):
    """The same trade before the market is taken out."""
    k = _key(d)
    _, r = _book(d, k).rows(k, int(h))
    return r if r is not None else np.full(len(d), np.nan)


def cost(d):
    """The round trip's cost in % on each day, from what the stock trades."""
    k = _key(d)
    b = _book(d, k)
    return cost_pct(b.d[k][3]) if k in b.d else np.full(len(d), float(cost_pct(0.0)))


def day(d):
    return d.index.values.astype("datetime64[D]").astype(np.int64)


# ---------- the honest t ----------
def by_day(x, days):
    """Each day once: (days, the average of x on that day)."""
    ud, inv = np.unique(days, return_inverse=True)
    if not len(ud):
        return ud, np.array([])
    return ud, np.bincount(inv, weights=x) / np.bincount(inv)


def block_t(x, days, h, grid=None):
    """(average of the days, t over blocks of 2h sessions, number of blocks). `grid`: every session there was, so a gap
    between two signals is a gap and not a neighbour."""
    x, days = np.asarray(x, float), np.asarray(days)
    ok = np.isfinite(x)
    ud, m = by_day(x[ok], days[ok])
    if len(ud) < 2:
        return (float(m.mean()) if len(m) else 0.0), 0.0, len(ud)
    g = np.unique(days if grid is None else grid)
    b = np.searchsorted(g, ud) // max(2, 2 * int(h))
    _, inv = np.unique(b, return_inverse=True)
    w = np.bincount(inv, weights=m) / np.bincount(inv)
    if len(w) < MIN_BLOCKS:
        return float(m.mean()), 0.0, len(w)
    sd = float(w.std(ddof=1))
    return float(m.mean()), (float(w.mean() / (sd / math.sqrt(len(w)))) if sd > 1e-12 else 0.0), len(w)


# ---------- the seal ----------
def cut(days):
    """The day the history is sealed at: SEAL, or the last 40% when the table does not reach far enough on both sides."""
    u = np.unique(days)
    if not len(u):
        return None
    s = int(np.datetime64(SEAL, "D").astype(np.int64))
    if (u < s).sum() >= 250 and (u >= s).sum() >= 120:
        return s
    return int(u[int(len(u) * 0.6)])


def parts(days):
    """(looked-in rows, sealed rows) with the embargo between them."""
    c = cut(days)
    if c is None:
        z = np.zeros(len(days), bool)
        return z, z
    u = np.unique(days)
    i = max(0, int(np.searchsorted(u, c)) - EMBARGO)
    return days < u[i], days >= c


def p_of(t):
    """One-sided p of a t (normal: the blocks are many)."""
    return 0.5 * math.erfc(float(t) / math.sqrt(2)) if t is not None else 1.0


def fdr_line(ps, q=FDR):
    """Benjamini-Hochberg: the largest p accepted among all the sealed tests ever opened (0.0 when none is)."""
    p = sorted(float(x) for x in ps)
    best = 0.0
    for i, x in enumerate(p, 1):
        if x <= q * i / len(p):
            best = x
    return best


def need_t(ps, q=FDR):
    """The sealed t the next idea must reach, given the p of every idea opened so far (its own place included)."""
    n = len(list(ps)) + 1
    k = sum(1 for x in ps if x <= q * (sum(1 for y in ps if y <= x) + 1) / n) + 1
    p = q * k / n
    lo, hi = 0.0, 8.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if p_of(mid) > p else (lo, mid)
    return round(max(SEAL_T, hi), 2)
