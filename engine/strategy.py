"""Three roles: Researcher (studies) -> Analyst (predicts) -> Decider (chooses with capital).

v0.3: one scoring function (score_row) shared by the live run and the backtest; a test proves the
backtest scores equal the live analysis on every prefix, so backtest numbers describe the real app.
"""
from dataclasses import dataclass, asdict, field
import math
import pandas as pd
from .indicators import add_all, sma
from . import costs

# Reference cost the model and the pattern tests are trained on (kept fixed so the system's choices don't move).
# It is NOT what Thndr charges: a real order costs 2 EGP + 0.175% + FRA (engine/costs.py), 0.235% a side on
# 5,000 EGP. Numbers shown to the user add REAL_EXTRA_RT_PCT so they are at the real cost.
FEE_PCT_PER_SIDE = 0.10
# what the real Thndr round trip on a 5,000 EGP position costs on top of the reference cost (about 0.27 points)
REAL_EXTRA_RT_PCT = round(2 * (costs.real_side_pct() - FEE_PCT_PER_SIDE), 3)
MIN_BARS = 60
WEIGHTS = {"trend": 25, "momentum": 25, "volatility": 20, "rel_strength": 20, "volume": 10}
REQ = ("sma20", "sma50", "rsi", "hist", "atr", "vol_ratio")


@dataclass
class Signal:
    symbol: str
    score: float
    entry: float
    stop: float
    target: float
    gain_pct: float
    risk_pct: float
    rr: float
    net_gain_pct: float
    regime: str = "unknown"
    parts: dict = field(default_factory=dict)
    shares: int = 0
    cost: float = 0.0
    reasons: str = ""

    def to_dict(self):
        d = asdict(self)
        return {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in d.items()}


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, float(x)))


def regime_series(index_df) -> pd.Series:
    """Causal market regime per index date: bull / neutral / bear (unknown before 50 bars)."""
    c = index_df["close"].astype(float)
    s20, s50 = sma(c, 20), sma(c, 50)
    lab = pd.Series("neutral", index=c.index, dtype=object)
    lab[(c > s20) & (s20 > s50)] = "bull"
    lab[(c < s50) & (s20 < s50)] = "bear"
    lab[s50.isna()] = "unknown"
    return lab


def market_regime(index_df) -> str:
    if index_df is None or len(index_df) == 0:
        return "unknown"
    return str(regime_series(index_df).iloc[-1])


def _rs_core(r20, r50):
    """0..1 where 0.5 = in line with the index; +10% average outperformance -> 1.0."""
    return _clamp(0.5 + ((r20 + r50) / 2) * 5)


def _rel_strength(close: pd.Series, index_df):
    if index_df is None or len(index_df) < 51 or len(close) < 51:
        return None
    ic = index_df["close"]
    return _rs_core(close.iloc[-1] / close.iloc[-21] - ic.iloc[-1] / ic.iloc[-21],
                    close.iloc[-1] / close.iloc[-51] - ic.iloc[-1] / ic.iloc[-51])


def score_row(symbol, last, prev, rs, regime, fee=FEE_PCT_PER_SIDE):
    """Score one day from its indicator row (Series or dict) and the previous row."""
    if any(pd.isna(last[k]) for k in REQ):
        return None
    c, atr_v = float(last["close"]), float(last["atr"])
    if c <= 0 or atr_v <= 0:
        return None
    t = 1.0 if c > last["sma20"] > last["sma50"] else 0.5 if c > last["sma50"] else 0.25 if c > last["sma20"] else 0.0
    r = 1.0 if (45 <= last["rsi"] <= 65 and last["rsi"] > prev["rsi"]) else 0.5 if 40 <= last["rsi"] <= 70 else 0.0
    m = 1.0 if (last["hist"] > 0 and last["hist"] > prev["hist"]) else 0.5 if last["hist"] > 0 else 0.0
    v = _clamp((0.06 - atr_v / c) / 0.04)
    vol = 1.0 if last["vol_ratio"] > 1.2 else 0.5 if last["vol_ratio"] > 0.8 else 0.0
    parts = {"trend": t, "momentum": (r + m) / 2, "volatility": v,
             "rel_strength": 0.5 if rs is None else rs, "volume": vol}
    score = sum(WEIGHTS[k] * parts[k] for k in WEIGHTS)
    if regime == "bear":
        score *= 0.8  # downgrade positive signals in a falling market
    stop, target = c - 1.5 * atr_v, min(c + 2.5 * atr_v, c * 1.10)  # EGX daily limit 10%
    gain, risk = (target - c) / c * 100, (c - stop) / c * 100
    why = [k for k in WEIGHTS if parts[k] >= 0.75]
    if rs is None:
        why.append("no index data (RS neutral)")
    return Signal(symbol, float(score), c, stop, target, gain, risk, gain / risk, gain - 2 * fee, str(regime),
                  {k: round(float(x), 2) for k, x in parts.items()}, reasons=", ".join(why))


def analyse(symbol: str, df: pd.DataFrame, index_df=None, fee=FEE_PCT_PER_SIDE):
    """Live use: score the last bar."""
    if df is None or len(df) < MIN_BARS:
        return None
    d = add_all(df)
    return score_row(symbol, d.iloc[-1], d.iloc[-2], _rel_strength(d["close"], index_df), market_regime(index_df), fee)


def signals_all_days(symbol, df, index_df=None, fee=FEE_PCT_PER_SIDE):
    """Score every day i using only data up to i. All indicators are causal, so this equals
    analyse(df.iloc[:i+1], index_df.loc[:date_i]) for every i (checked by tests)."""
    if df is None or len(df) < MIN_BARS:
        return []
    d = add_all(df)
    rows = d.to_dict("records")
    cl = d["close"].to_numpy(dtype=float)
    has_idx = index_df is not None and len(index_df) > 0
    if has_idx:
        ic = index_df["close"].to_numpy(dtype=float)
        ipos = index_df.index.searchsorted(d.index, side="right") - 1
        reg = regime_series(index_df).to_numpy(dtype=object)
    out = []
    for i in range(MIN_BARS - 1, len(d)):
        rs, regime = None, "unknown"
        if has_idx and ipos[i] >= 0:
            p = ipos[i]
            regime = reg[p]
            if i >= 50 and p >= 50:
                rs = _rs_core(cl[i] / cl[i - 20] - ic[p] / ic[p - 20], cl[i] / cl[i - 50] - ic[p] / ic[p - 50])
        out.append((i, score_row(symbol, rows[i], rows[i - 1], rs, regime, fee)))
    return out


def decide(analysed, capital: float, min_score=60, min_rr=1.5, min_net=0.5, max_positions=2, top=4):
    """Filter, rank, and size positions from the capital. Returns (picks, watchlist)."""
    ok = [s for s in analysed if s and s.score >= min_score and s.rr >= min_rr and s.net_gain_pct >= min_net]
    ok.sort(key=lambda s: (s.score, s.rr), reverse=True)
    picks, left = [], capital
    slot = capital / max(1, min(max_positions, len(ok))) if ok else 0
    for s in ok:
        if len(picks) >= max_positions:
            break
        n = math.floor(min(slot, left) / s.entry)
        if n >= 1:
            s.shares, s.cost = n, round(n * s.entry, 2)
            left -= s.cost
            picks.append(s)
    return picks, ok[:top]
