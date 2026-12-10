"""Money management: one rule set used by the backtest, the executive (live decisions) and the journal.

1. Each position gets its slot's money (account / slots), cut so that hitting the stop loses at most
   RISK_CAP of the account.
2. Whole shares only, real Thndr costs on the EGP amount (costs.py) plus slippage.
3. A trade whose target is smaller than MIN_GAIN_COST x its round-trip cost is skipped: the fees
   would eat most of the expected gain.
4. Circuit breaker: after a KILL_DD drop from the account's peak, no new entries for PAUSE_DAYS;
   the peak is reset when trading resumes.
"""
import datetime as dt
import math
from . import costs

RISK_CAP = 0.02
MIN_GAIN_COST = 3.0
KILL_DD = 0.10
PAUSE_DAYS = 14
MAX_ADV = 0.05   # never buy more than 5% of the stock's average daily traded value (fills near the plan price)


def position(equity, slot_money, entry, risk_pct, gain_pct, risk_cap=RISK_CAP, min_ratio=MIN_GAIN_COST,
             slippage=costs.SLIPPAGE_PCT, adv=None, max_adv=MAX_ADV):
    """How many shares to buy and what the trade costs. ok=False with why='capital' (can't afford one
    share) or why='cost' (target too small for the fees on this amount)."""
    budget = slot_money
    if risk_cap and risk_pct and risk_pct > 0:
        budget = min(budget, equity * risk_cap / (risk_pct / 100))
    if adv and max_adv and adv > 0:  # liquidity cap: a big order in a thin stock moves the price against you
        budget = min(budget, adv * max_adv)
    ok_in = entry and entry > 0 and budget == budget and math.isfinite(budget / entry)   # NaN / inf in: no trade
    shares = math.floor(budget / entry) if ok_in else 0
    value = shares * entry
    if shares < 1:
        return {"ok": False, "why": "capital", "shares": 0, "value": 0.0, "cost_pct": None, "cost_egp": None,
                "net_gain_pct": None, "risk_egp": None}
    cost_pct = costs.round_trip_pct(value) + 2 * slippage
    ok = not min_ratio or gain_pct >= min_ratio * cost_pct
    return {"ok": bool(ok), "why": None if ok else "cost", "shares": int(shares), "value": round(value, 2),
            "cost_pct": round(cost_pct, 3), "cost_egp": round(value * cost_pct / 100, 2),
            "net_gain_pct": round(gain_pct - cost_pct, 2),
            "risk_egp": round(value * (risk_pct / 100 + cost_pct / 100), 2)}


def _day(d):
    if isinstance(d, str):
        return dt.date.fromisoformat(d[:10])
    return d.date() if hasattr(d, "date") and not isinstance(d, dt.date) else d


class Breaker:
    """Circuit breaker fed with realized equity after each closed trade (same logic live and in the backtest)."""

    def __init__(self, kill_dd=KILL_DD, pause_days=PAUSE_DAYS):
        self.kill_dd, self.pause_days = kill_dd, pause_days
        self.peak, self.resume, self.pauses = None, None, []

    def update(self, d, equity):
        d = _day(d)
        if self.resume is not None:
            if d < self.resume:
                return
            self.resume, self.peak = None, equity
        self.peak = equity if self.peak is None else max(self.peak, equity)
        if equity <= self.peak * (1 - self.kill_dd):
            self.resume = d + dt.timedelta(days=self.pause_days)
            self.pauses.append((d, self.resume))

    def blocked(self, today):
        return self.resume is not None and _day(today) < self.resume


def breaker(curve, kill_dd=KILL_DD, pause_days=PAUSE_DAYS):
    """curve: [(date, equity)] in time order. Returns the pauses [(start, end)] it would trigger."""
    b = Breaker(kill_dd, pause_days)
    for d, e in curve:
        b.update(d, e)
    return b.pauses


def paused_until(curve, today, kill_dd=KILL_DD, pause_days=PAUSE_DAYS):
    """End date of the pause in force on `today`, or None."""
    b = Breaker(kill_dd, pause_days)
    for d, e in curve:
        b.update(d, e)
    return b.resume if b.blocked(today) else None
